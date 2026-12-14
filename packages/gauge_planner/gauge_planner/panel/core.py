"""The sampling core and the live session behind the browser panel.

`PanelCore` holds the loaded DiPPeR policy, the Neural IRIS adapter and the maze dataset,
and turns one request into a plan. `LiveSession` runs that core in a closed loop: it
plans from the current position, hands the trajectory to the MPCC controller, and replans
when the controller stops or the goal moves.

The dataset is optional. Without `data/` the panel still serves random maps, because a
random map only needs an occupancy grid and the same condition image.
"""

from __future__ import annotations

import base64
import threading
import time
import traceback
from pathlib import Path
from random import getrandbits as randbits
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from scipy.ndimage import median_filter

from ..control import PlanCandidate, RealtimeSession, replay_plan
from ..control.bridge import CONSTRAINT_MARGIN_DEFAULT, DEFAULT_SPEED, jsonable
from ..paths import (BASE_WEIGHT, DATA_DIR_NAME, ENV_BASE, ENV_FULL, ENV_NOINJECT,
                     ENV_SIDE, FULL_STATE_WEIGHT, NOINJECT_WEIGHT, SIDE_WEIGHT,
                     DataNotFound, WeightsNotFound, ensure_iris_assets,
                     ensure_vendored_paths, pairing_csv_for, resolve_checkpoint,
                     resolve_data_dir)
from .maps import obstacle_count, random_obstacle_map

ensure_vendored_paths()

from .._vendor.safety_diffusion.data import MazeDataset  # noqa: E402
from .._vendor.safety_diffusion.data.gauge_dataset import trajectory_window  # noqa: E402
from .._vendor.safety_diffusion.data.traj_map import wall_hits  # noqa: E402
from .._vendor.safety_diffusion.gauge import diffusion_schedule, gauge_values  # noqa: E402
from .._vendor.safety_diffusion.gauge.schedule import (  # noqa: E402
    GUIDANCE_STEPS, NUM_TIMESTEPS)
from .._vendor.safety_diffusion.models import GaugeDiPPERPolicy  # noqa: E402
from .._vendor.safety_diffusion.sampling.neural_iris_adapter import (  # noqa: E402
    NeuralIRISAdapter)
from .._vendor.safety_diffusion.sampling.ray_iris_adapter import (  # noqa: E402
    make_iris_adapter)
from .._vendor.safety_diffusion.sampling.regions import (  # noqa: E402
    regions_from_guide_detailed, regions_to_unit_box)
from .._vendor.safety_diffusion.sampling.safe_guide import (  # noqa: E402
    inflate_occupancy, search_safe_path, simplify_path, smooth_path)
from .._vendor.safety_diffusion.training import GaugeSampler  # noqa: E402

DEFAULT_MODEL = "centroid_distilled"
MODEL_PRESETS = {
    "centroid_ddpm": ("质心完整版 20+80", GUIDANCE_STEPS,
                      tuple(range(NUM_TIMESTEPS - GUIDANCE_STEPS - 1, -1, -1))),
    "centroid_distilled": ("质心加速版 2+8", 2, (79, 55, 32, 16, 8, 4, 2, 0)),
    "noinject_full": ("无注入完整版 2+80", 2, tuple(range(NUM_TIMESTEPS - GUIDANCE_STEPS - 1, -1, -1))),
}
NOISE_MODES = {
    "off": ("不加噪（入口与逐步都为 0）", 0.0, 0.0),
    "entry": ("只加入口噪声", 1.0, 0.0),
    "step": ("只加逐步噪声", 0.0, 1.0),
    "both": ("标准 DDPM（入口 + 逐步）", 1.0, 1.0),
}
MODEL_NOISE = {"centroid_ddpm": "off", "centroid_distilled": "off", "noinject_full": "both"}
DEFAULT_CLEARANCE_BETA = 0.0
"""Obstacle-clearance weight of the guidance search; 0 leaves the path to the grid."""
DEFAULT_SEARCH_ALPHA = 0.0
"""Goal-distance weight of the guidance search; 0 keeps only the guidance field."""
RESOLUTION_M = 0.1
MAP_SIZE_M = 10.0
TRAJECTORY_LENGTH = 160
SPIKE_MEDIAN_WINDOW = 5
SPIKE_THRESHOLD_M = 0.02
SWITCH_T = NUM_TIMESTEPS - GUIDANCE_STEPS


def _weight(name: str, env_name: str) -> Optional[Path]:
    """A checkpoint the panel needs, or None so the page can report it."""
    try:
        return resolve_checkpoint(name, env_name=env_name)
    except WeightsNotFound:
        return None


CHECKPOINT = _weight(BASE_WEIGHT, ENV_BASE)
"""Base DiPPeR weights; every preset starts from here."""
CENTROID_CHECKPOINT = _weight(SIDE_WEIGHT, ENV_SIDE)
"""Centroid side branch: the full 20 + 80 model."""
CENTROID_DISTILLED_CHECKPOINT = _weight(FULL_STATE_WEIGHT, ENV_FULL)
"""Centroid distillation: the 2 + 8 accelerated model."""
NOINJECT_CHECKPOINT = _weight(NOINJECT_WEIGHT, ENV_NOINJECT)
"""Full-state arm retrained with the polygon injection switched off."""


def model_config(model: str, noise: Optional[str] = None) -> Dict[str, Any]:
    if model not in MODEL_PRESETS:
        raise ValueError(f"unknown panel model: {model!r}")
    noise = MODEL_NOISE.get(model, "off") if noise is None else noise
    if noise not in NOISE_MODES:
        raise ValueError(f"unknown noise mode: {noise!r}; expected one of {sorted(NOISE_MODES)}")
    label, guide_calls, timesteps = MODEL_PRESETS[model]
    noise_label, switch_scale, step_scale = NOISE_MODES[noise]
    return {"model": model, "model_label": label, "guidance_steps": guide_calls,
            "constrained_steps": len(timesteps), "constrained_timesteps": list(timesteps),
            "noise": noise, "noise_label": noise_label,
            "switch_noise_scale": switch_scale, "constrained_noise_scale": step_scale}


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * (MAP_SIZE_M / 2.0)


def metres_to_unit(points_m: np.ndarray) -> np.ndarray:
    """Panel metres [0, 10] to the network's unit box; inverse of to_metres."""
    return np.asarray(points_m, dtype=np.float64) * (2.0 / MAP_SIZE_M) - 1.0


def unit_from_dataset(points_m: np.ndarray) -> np.ndarray:
    """Dataset metres [-5, 5] to the network's unit box: the map is 10 m wide."""
    return np.asarray(points_m, dtype=np.float64) * (2.0 / MAP_SIZE_M)


def points_payload(points_m: np.ndarray) -> List[List[Optional[float]]]:
    return jsonable(np.asarray(points_m, dtype=np.float64))


def segments_are_free(blocked: np.ndarray, points_unit: np.ndarray) -> bool:
    points_m = to_metres(points_unit)
    # If the bounding rectangle is clear, every segment inside it is clear.
    # Pad at grid boundaries to cover rounding in the exact traversal below.
    low_x, low_y = np.floor((points_m.min(axis=0) - 1e-10) / RESOLUTION_M).astype(int)
    high_x, high_y = np.floor((points_m.max(axis=0) + 1e-10) / RESOLUTION_M).astype(int)
    height, width = blocked.shape
    if (0 <= low_x <= high_x < width and 0 <= low_y <= high_y < height
            and not blocked[low_y:high_y + 1, low_x:high_x + 1].any()):
        return True

    for start, end in zip(points_m[:-1], points_m[1:]):
        cuts = [0.0, 1.0]
        # Split at grid boundaries so a short crossing through a cell is checked too.
        for a, b in zip(start / RESOLUTION_M, end / RESOLUTION_M):
            if a != b:
                boundaries = np.arange(np.floor(min(a, b)) + 1, np.ceil(max(a, b)))
                cuts.extend((boundaries - a) / (b - a))
        cuts = np.sort(cuts)
        probes = np.r_[cuts, (cuts[:-1] + cuts[1:]) / 2]
        samples = start + probes[:, None] * (end - start)
        if wall_hits(blocked, samples - MAP_SIZE_M / 2):
            return False
    return True


def smooth_final_trajectory(points: np.ndarray, blocked: np.ndarray, regions) -> np.ndarray:
    if len(points) < SPIKE_MEDIAN_WINDOW or not np.isfinite(points).all():
        return points

    A, bias, centre, mask = regions
    result = points.copy()
    candidate = median_filter(points, size=(SPIKE_MEDIAN_WINDOW, 1), mode="nearest")
    inside = gauge_values(candidate, centre, A, bias, mask) < 1.0
    displacement_m = np.linalg.norm(candidate - points, axis=1) * (MAP_SIZE_M / 2)
    for i in range(1, len(result) - 1):
        if not inside[i] or displacement_m[i] < SPIKE_THRESHOLD_M:
            continue
        proposed = candidate[i]
        if segments_are_free(blocked, np.stack((result[i - 1], proposed, result[i + 1]))):
            result[i] = proposed
    return result


class PanelCore:
    """Holds the loaded models and runs one sample per request."""

    def __init__(self, device: str = "cuda", inflation: int = 3, stations: int = 80,
                 clearance_beta: float = DEFAULT_CLEARANCE_BETA,
                 alpha: float = DEFAULT_SEARCH_ALPHA):
        self.device = device
        self.inflation = int(inflation)
        self.clearance_beta = float(clearance_beta)
        self.alpha = float(alpha)
        self.stations = int(stations)
        self.dataset: Optional[MazeDataset] = None
        self.adapter: Optional[NeuralIRISAdapter] = None
        self.samplers: Dict[Any, GaugeSampler] = {}
        self.ready = False
        self.error: Optional[str] = None
        self.last_plan: Optional[Dict[str, Any]] = None
        self.last_request: Optional[Dict[str, Any]] = None
        self.last_live = None
        self._run_lock = threading.Lock()

    def load(self) -> None:
        try:
            torch.set_num_threads(2)
            self.dataset = self._open_dataset()
            ensure_iris_assets()
            # Match the evaluated search and region construction.
            self.adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device=self.device)
            self._alphas = diffusion_schedule()["alphas_cumprod"]
            self._sampler_for(DEFAULT_MODEL)
            self.ready = True
            print("model ready on %s" % self.device, flush=True)
        except Exception as exc:  # keep the server alive so the page can show it
            self.error = "%s: %s" % (type(exc).__name__, exc)
            traceback.print_exc()

    @staticmethod
    def _open_dataset() -> Optional[MazeDataset]:
        """The maze dataset, or None when it is absent (random maps still work)."""
        try:
            directory = resolve_data_dir()
        except DataNotFound as exc:
            print("maze dataset unavailable (%s); the panel only offers random maps"
                  % str(exc).splitlines()[0], flush=True)
            return None
        return MazeDataset(directory, pairing_csv=pairing_csv_for(directory))

    def _dataset(self) -> MazeDataset:
        if self.dataset is None:
            raise RuntimeError("地图数据集不可用；请用随机地图，或把 %s 放到 data/ 下"
                               % DATA_DIR_NAME)
        return self.dataset

    def _sampler_for(self, model: str, noise: Optional[str] = None) -> GaugeSampler:
        config = model_config(model, noise)
        key = (model, config["noise"])
        if key not in self.samplers:
            missing = [name for name, path in (("base", CHECKPOINT),
                                              ("centroid", CENTROID_CHECKPOINT),
                                              ("distilled", CENTROID_DISTILLED_CHECKPOINT),
                                              ("noinject", NOINJECT_CHECKPOINT))
                       if path is None]
            if missing:
                raise RuntimeError("找不到面板权重 %s；用 GAUGE_PLANNER_WEIGHTS 指向模型目录"
                                   % ", ".join(missing))
            policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=self.device)
            side_branch = True
            if model == "centroid_distilled":
                state = torch.load(CENTROID_DISTILLED_CHECKPOINT, map_location="cpu", weights_only=True)
                policy.load_state_dict(state, strict=True)
            elif model == "noinject_full":
                state = torch.load(NOINJECT_CHECKPOINT, map_location="cpu", weights_only=True)
                policy.load_state_dict(state.get("state_dict", state), strict=True)
                side_branch = False
            else:
                policy.load_side_branch(CENTROID_CHECKPOINT)
            policy.to(self.device).eval()
            self.samplers[key] = GaugeSampler(
                policy, alphas_cumprod=self._alphas, device=self.device,
                on_inverse_failure="mark", guidance_steps=config["guidance_steps"],
                constrained_steps=config["constrained_steps"],
                constrained_timesteps=config["constrained_timesteps"],
                side_branch=side_branch,
                switch_noise_scale=config["switch_noise_scale"],
                constrained_noise_scale=config["constrained_noise_scale"])
        return self.samplers[key]

    # -- read-only endpoints -------------------------------------------------
    @staticmethod
    def _grid_payload(blocked: np.ndarray) -> Dict[str, Any]:
        height, width = blocked.shape
        return {"width": int(width), "height": int(height),
                "resolution_m": RESOLUTION_M, "map_size_m": MAP_SIZE_M,
                "blocked_b64": base64.b64encode(blocked.tobytes()).decode("ascii")}

    def map_payload(self, mid: int) -> Dict[str, Any]:
        dataset = self._dataset()
        blocked = np.asarray(dataset.blocked(mid), dtype=np.uint8)
        indices = [k for k in range(100)
                   if (Path(dataset.data_dir) / ("maze_%d_traj_%d.npy" % (mid, k))).is_file()]
        return {**self._grid_payload(blocked), "mid": mid, "traj_indices": indices}

    def random_map_payload(self, seed: Optional[int]) -> Dict[str, Any]:
        seed = randbits(32) if seed is None else seed
        blocked = random_obstacle_map(seed, self.inflation)
        return {**self._grid_payload(blocked), "mid": None, "random_map_seed": seed,
                "obstacle_count": obstacle_count(blocked)}

    def traj_payload(self, mid: int, k: int) -> Dict[str, Any]:
        """Endpoints of the first 160-point window, the unit the network plans in.

        The dataset trajectory is far longer than one plan and its step is the
        ~0.05 m the base network was trained on, so the endpoints of the full
        trajectory would stretch the 160 output points over tens of metres.
        """
        points = np.asarray(self._dataset().trajectory(int(mid), int(k)), dtype=np.float64)
        window = trajectory_window(points, TRAJECTORY_LENGTH, start=0)
        return {"mid": int(mid), "k": int(k),
                "total_points": int(points.shape[0]),
                "window_points": int(window.shape[0]),
                "start_unit": jsonable(unit_from_dataset(window[0])),
                "goal_unit": jsonable(unit_from_dataset(window[-1]))}

    # -- the sample ----------------------------------------------------------
    def sample(self, mid: Optional[int], start_unit, goal_unit, seed: Optional[int],
               model: str = DEFAULT_MODEL, *,
               noise: Optional[str] = None,
               random_map_seed: Optional[int] = None,
               search_inflation: bool = True,
               accumulated_field: bool = False,
               alpha: Optional[float] = None,
               clearance_beta: Optional[float] = None, plan_out=None) -> Dict[str, Any]:
        if not self.ready:
            raise RuntimeError("the model is still loading")
        alpha = self.alpha if alpha is None else float(alpha)
        clearance_beta = (self.clearance_beta if clearance_beta is None
                          else float(clearance_beta))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1, got %r" % (alpha,))
        if not np.isfinite(clearance_beta) or clearance_beta < 0.0:
            raise ValueError("clearance_beta must be finite and >= 0, got %r"
                             % (clearance_beta,))
        if (mid is None) == (random_map_seed is None):
            raise ValueError("select either a dataset map or a random map seed")
        if random_map_seed is None:
            blocked = np.asarray(self._dataset().blocked(mid))
            condition = self._dataset().condition_image(mid)
        else:
            blocked = random_obstacle_map(random_map_seed, self.inflation)
            condition = np.broadcast_to(blocked[..., None], (*blocked.shape, 3)).astype(np.float32) * 100
        start_unit = np.asarray(start_unit, dtype=np.float64).reshape(2)
        goal_unit = np.asarray(goal_unit, dtype=np.float64).reshape(2)
        for name, point in (("start", start_unit), ("goal", goal_unit)):
            if np.any(np.abs(point) > 1.0 + 1e-9):
                raise ValueError(
                    "%s_unit [%.4f, %.4f] is outside the [-1, 1] unit box; map metres m "
                    "convert as u = m / 5 - 1" % ((name,) + tuple(point)))
            if not self._is_free(blocked, to_metres(point)):
                raise ValueError("%s (%.2f, %.2f m) sits on a blocked cell; move it off the walls"
                                 % ((name,) + tuple(to_metres(point))))
        inflation_cells = self.inflation if search_inflation else 0
        warnings = self._clearance_warnings(blocked, start_unit, goal_unit, inflation_cells)

        image = torch.as_tensor(condition).permute(2, 0, 1).unsqueeze(0).float()
        start = torch.tensor(start_unit[None], dtype=torch.float32)
        goal = torch.tensor(goal_unit[None], dtype=torch.float32)
        trace: Dict[str, Any] = {}

        def provider(guide_unit: np.ndarray, device_name: str):
            guide = np.asarray(guide_unit[0], dtype=np.float64)
            path_m, info = search_safe_path(blocked, guide, inflation_cells=inflation_cells,
                                           clearance_beta=clearance_beta, alpha=alpha,
                                           field_cost_weight=4.0 if accumulated_field else None)
            smoothed = simplify_path(smooth_path(path_m, iterations=3), tolerance_m=0.05)
            seq, stations_m, iris = regions_from_guide_detailed(
                smoothed - 0.5 * MAP_SIZE_M, blocked, self.adapter,
                stations=self.stations, on_invalid="copy_previous")
            A, bias, centre, mask = regions_to_unit_box(seq)
            trace.update({"guide": guide, "path_m": path_m, "smoothed_m": smoothed,
                          "stations_m": stations_m, "seq": seq, "iris": iris,
                          "info": info, "regions": (A, bias, centre, mask)})
            return A[None], bias[None], centre[None], mask[None]

        with self._run_lock:
            sampler = self._sampler_for(model, noise)
            started = time.perf_counter()
            result = sampler.sample(image=image, start=start, goal=goal,
                                         region_provider=provider, seed=seed,
                                         record_steps=True)
            elapsed = time.perf_counter() - started

        # kept so a track replay can replan from the vehicle to the same goal
        settings = {"mid": mid, "goal_unit": np.asarray(goal_unit, dtype=np.float64),
                             "seed": seed, "model": model,
                             "noise": model_config(model, noise)["noise"],
                             "random_map_seed": random_map_seed,
                             "search_inflation": bool(search_inflation),
                             "accumulated_field": bool(accumulated_field),
                             "alpha": float(alpha), "clearance_beta": float(clearance_beta)}
        warnings.extend(self._region_warnings(trace, start_unit, goal_unit, result))
        payload = self._payload(mid, seed, start_unit, goal_unit, result, trace, elapsed, warnings,
                             model, blocked, random_map_seed, noise=noise,
                             alpha=alpha, clearance_beta=clearance_beta)

        # Bind the displayed, smoothed trajectory to this exact inference.
        trajectory = np.asarray(payload["final"]["points_m"], dtype=float)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(trajectory, axis=0),
                                                              axis=1))])
        regions = [{"A": region.A, "bias": region.bias} for region in trace["seq"].regions]
        plan = {"trajectory_m": trajectory, "arc_length": arc, "regions": regions}
        if plan_out is not None:
            plan_out.update(plan)
        else:
            with self._run_lock:
                self.last_plan, self.last_request = plan, settings
        return payload


    def track(self, speed: Optional[float] = None, accel_max: Optional[float] = None,
              horizon: Optional[int] = None, margin: Optional[float] = None,
              replan_s: Optional[float] = None,
              replan_goal: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Replay the last plan under the HPIPM MPCC and return the animation frames.

        Each frame carries the position, the velocity command, the travelled path up to
        that step and the prediction horizon the controller solved for, so the panel can
        draw the current state, the trail and the look-ahead.
        """
        with self._run_lock:
            plan, settings = self.last_plan, self.last_request
        if plan is None:
            raise ValueError("generate a trajectory first")
        goal_m = None if replan_goal is None else np.asarray(replan_goal, dtype=np.float64)
        if goal_m is None and settings is not None:
            goal_m = to_metres(np.asarray(settings["goal_unit"], dtype=np.float64))
        result = replay_plan(
            plan, speed=speed, accel_max=accel_max, horizon=horizon, margin=margin,
            replan_every=replan_s, replan_goal=goal_m,
            replanner=None if settings is None else self._replanner(settings))
        payload = result.to_dict()
        if replan_goal is not None:
            payload["summary"]["replan_goal_m"] = np.round(
                np.asarray(replan_goal, dtype=np.float64), 3).tolist()
        return payload

    def _replanner(self, settings: Dict[str, Any]):
        """A callback that samples the same map, model and search from a new start."""

        def replan(position_m, goal_m):
            plan: Dict[str, Any] = {}
            payload = self.sample(
                settings["mid"], metres_to_unit(position_m), metres_to_unit(goal_m),
                settings["seed"], model=settings["model"],
                random_map_seed=settings["random_map_seed"],
                search_inflation=settings["search_inflation"],
                accumulated_field=settings["accumulated_field"],
                alpha=settings["alpha"], clearance_beta=settings["clearance_beta"],
                plan_out=plan)
            final = payload.get("final") or {}
            return PlanCandidate.from_plan(
                plan, wall_hits=int(final.get("wall_hits", 0)),
                inside_fraction=final.get("inside_fraction"), payload=payload,
                warnings=list(payload.get("warnings") or []))

        return replan


    def live_start(self, start_m, goal_m, speed: Optional[float] = None,
                   margin: Optional[float] = None, horizon: Optional[int] = None,
                   mid=None, random_map_seed=None) -> Dict[str, Any]:
        """Start a real-time run: plan once, then keep replanning on demand."""
        self.live_stop()
        session = LiveSession(self,
                              speed=float(DEFAULT_SPEED if speed is None else speed),
                              margin=float(CONSTRAINT_MARGIN_DEFAULT if margin is None
                                           else margin),
                              horizon=int(30 if horizon is None else horizon),
                              mid=None if mid is None else int(mid),
                              random_map_seed=(None if random_map_seed is None
                                               else int(random_map_seed)))
        session.start(start_m, goal_m)
        self.last_live = session
        return session.snapshot(0, -1)

    def live_stop(self) -> Dict[str, Any]:
        if self.last_live is not None:
            self.last_live.stop()
            self.last_live = None
        return {"running": False, "status": "已停止"}


    def live_snapshot(self, since: int = 0, regions_since: int = -1) -> Dict[str, Any]:
        if self.last_live is None:
            return {"running": False, "status": "未开始", "trail": [], "trail_total": 0}
        return self.last_live.snapshot(since, regions_since)

    def live_speed(self, speed: float) -> Dict[str, Any]:
        if self.last_live is None:
            raise ValueError("实时会话还没有开始")
        self.last_live.set_speed(speed)
        return {"ok": True, "speed": float(speed)}

    def live_goal(self, goal_m) -> Dict[str, Any]:
        if self.last_live is None:
            raise ValueError("实时会话还没有开始")
        self.last_live.request_goal(goal_m)
        return {"ok": True, "goal_m": [round(float(goal_m[0]), 3),
                                       round(float(goal_m[1]), 3)]}

    @staticmethod
    def _is_free(blocked: np.ndarray, point_m: np.ndarray) -> bool:
        height, width = blocked.shape
        col = int(np.floor(point_m[0] / RESOLUTION_M))
        row = int(np.floor(point_m[1] / RESOLUTION_M))
        return 0 <= row < height and 0 <= col < width and blocked[row, col] == 0

    def _clearance_warnings(self, blocked: np.ndarray, start_unit, goal_unit,
                            inflation_cells: int) -> List[str]:
        if inflation_cells <= 0:
            return []
        inflated = inflate_occupancy(blocked, inflation_cells)
        out = []
        for name, point in (("start", start_unit), ("goal", goal_unit)):
            if not self._is_free(inflated, to_metres(point)):
                out.append("%s is closer than %.1f m to a wall; the safe search snaps it and "
                           "the first region may not contain it"
                           % (name, RESOLUTION_M * inflation_cells))
        return out

    def _region_warnings(self, trace, start_unit, goal_unit, result) -> List[str]:
        out: List[str] = []
        seq = trace.get("seq")
        if seq is None:
            out.append("no regions were built: the guidance phase produced no guide")
            return out
        if not seq.valid:
            out.append("some regions could not be verified; the sequence is marked invalid")
        A, bias, centre, mask = trace["regions"]
        last = len(centre) - 1
        for name, index, point in (("start", 0, start_unit), ("goal", last, goal_unit)):
            values = np.asarray(gauge_values(np.asarray(point)[None], centre[index:index + 1],
                                             A[index:index + 1], bias[index:index + 1],
                                             mask[index:index + 1]))
            if float(values.max()) >= 1.0:
                out.append("%s lies outside its convex region (g=%.2f); the inverse Gauge map "
                           "cannot place it, so the trajectory may come back invalid"
                           % (name, float(values.max())))
        if not bool(result["valid"][0]):
            out.append("the sampler marked this sample invalid: %d inverse-map failure(s)"
                       % len(result["failures"]))
        return out

    # -- payload -------------------------------------------------------------
    def _payload(self, mid: Optional[int], seed: Optional[int], start_unit, goal_unit,
                 result, trace, elapsed: float, warnings: List[str],
                 model: str, blocked: np.ndarray,
                 random_map_seed: Optional[int], *,
                 noise: Optional[str] = None,
                 alpha: float, clearance_beta: float) -> Dict[str, Any]:
        # kept apart from the loop-local `alpha` below, which is an alphas_cumprod value
        search_alpha = float(alpha)
        search_clearance = float(clearance_beta)
        seq = trace["seq"]
        regions_ready = seq is not None
        frames = []
        for entry in result["trajectory_steps"]:
            points = to_metres(np.asarray(entry["x0_hat"][0], dtype=np.float64))
            state = to_metres(np.asarray(entry["x_t"][0], dtype=np.float64))
            lam = entry["lambda"]
            alpha = float(self._alphas[int(entry["t"])])
            frames.append({
                "t": int(entry["t"]), "n": int(entry["n"]),
                "noise_level": round(float(np.sqrt(max(0.0, 1.0 - alpha))), 6),
                "stage": str(entry["stage"]),
                "lambda": None if not np.isfinite(lam) else round(float(lam), 6),
                "gate": round(float(entry["gate"]), 6),
                "regions_ready": bool(regions_ready and int(entry["t"]) <= SWITCH_T),
                "points_m": points_payload(points),
                "sample_m": points_payload(state),
            })

        polygons = [{"index": int(i), "kind": str(region.kind),
                     "centre_m": jsonable(region.centre),
                     "radius_m": round(float(region.radius), 6),
                     "points_m": points_payload(region.vertices)}
                    for i, region in enumerate(seq.regions)]
        ellipses = [{"index": int(i), "centre_m": jsonable(region.centre),
                     "a_m": round(float(region.a), 6), "b_m": round(float(region.b), 6),
                     "theta": round(float(region.theta), 6)}
                    for i, region in enumerate(trace["iris"])]

        final = np.asarray(result["trajectory"][0], dtype=np.float64)
        A, bias, centre, mask = trace["regions"]
        smoothing_applied = False
        if regions_ready and result["valid"][0]:
            smoothing_started = time.perf_counter()
            smoothed_final = smooth_final_trajectory(final, blocked, (A, bias, centre, mask))
            elapsed += time.perf_counter() - smoothing_started
            smoothing_applied = not np.array_equal(smoothed_final, final)
            final = smoothed_final
        final_m = to_metres(final)
        if smoothing_applied and frames:
            frames[-1]["points_m"] = points_payload(final_m)
        guide_m = to_metres(np.asarray(result["guide"][0], dtype=np.float64))
        values = np.asarray(gauge_values(final, centre, A, bias, mask)) if seq is not None \
            else np.array([np.nan])
        inside = float((values < 1.0).mean()) if seq is not None else None

        return jsonable({
            "map": mid, "random_map_seed": random_map_seed, "seed": seed,
            "alpha": round(search_alpha, 4),
            "clearance_beta": round(search_clearance, 4),
            **model_config(model, noise),
            "elapsed_s": round(float(elapsed), 2),
            "start_m": to_metres(start_unit), "goal_m": to_metres(goal_unit),
            "frames": frames,
            "regions": {"ready_t": SWITCH_T, "polygons": polygons,
                        "ellipses": ellipses,
                        "stations_m": points_payload(np.asarray(trace["stations_m"])
                                                     + 0.5 * MAP_SIZE_M)},
            "search": {"path_m": points_payload(trace["path_m"]),
                       "smoothed_m": points_payload(trace["smoothed_m"]),
                       "searched_length_m": trace["info"].get("searched_length_m"),
                       "guide_length_m": trace["info"].get("guide_length_m"),
                       "guide_wall_hits": trace["info"].get("guide_wall_hits"),
                       "alpha": round(search_alpha, 4),
                       "clearance_beta": round(search_clearance, 4),
                       "inflation_cells": trace["info"]["inflation_cells"],
                       "field_cost_weight": trace["info"]["field_cost_weight"],
                       "status": trace["info"].get("status")},
            "final": {"points_m": points_payload(final_m),
                      "smoothing_applied": smoothing_applied,
                      "wall_hits": int(wall_hits(blocked, final_m - 0.5 * MAP_SIZE_M)),
                      "inside_fraction": inside,
                      "g_median": float(np.median(values)) if seq is not None else None},
            "guide": {"points_m": points_payload(guide_m),
                      "wall_hits": int(wall_hits(blocked, guide_m - 0.5 * MAP_SIZE_M))},
            "warnings": warnings,
        })


class LiveSession(RealtimeSession):
    """A closed-loop panel run: the core plans, the controller ticks at 10 Hz."""

    def __init__(self, core: PanelCore, speed: float, margin: float, horizon: int,
                 mid=None, random_map_seed=None) -> None:
        super().__init__(speed, margin, horizon)
        self.core = core
        self.mid = None if mid is None else int(mid)
        self.random_map_seed = None if random_map_seed is None else int(random_map_seed)

    def plan(self, start_m, goal_m) -> PlanCandidate:
        """Sample a plan from the current position to the goal on the same map."""
        request = self._plan_request()
        plan: Dict[str, Any] = {}
        payload = self.core.sample(
            request.get("mid"), metres_to_unit(start_m), metres_to_unit(goal_m),
            request.get("seed"), model=request.get("model", DEFAULT_MODEL),
            random_map_seed=request.get("random_map_seed"),
            search_inflation=request.get("search_inflation", True),
            accumulated_field=request.get("accumulated_field", False),
            alpha=request.get("alpha"), clearance_beta=request.get("clearance_beta"),
            plan_out=plan)
        final = payload.get("final") or {}
        return PlanCandidate.from_plan(
            plan, wall_hits=int(final.get("wall_hits", 0)),
            inside_fraction=final.get("inside_fraction"), payload=payload,
            warnings=list(payload.get("warnings") or []))

    def _plan_request(self) -> Dict[str, Any]:
        """Model and search settings from the last generate, map identity from here.

        Mixing the two would plan on one map with the coordinates of another.
        """
        request = dict(self.core.last_request or {})
        request.setdefault("seed", None)
        request.setdefault("model", DEFAULT_MODEL)
        request.setdefault("search_inflation", True)
        request.setdefault("accumulated_field", False)
        request.setdefault("alpha", self.core.alpha)
        request.setdefault("clearance_beta", self.core.clearance_beta)
        request["mid"] = self.mid
        request["random_map_seed"] = self.random_map_seed
        return request