r"""Interactive panel: pick a map, click a start and a goal, watch the diffusion.

The panel is a local page served on 127.0.0.1; the browser draws it, this module
runs the pipeline. One request runs the whole main path: the network guidance
phase, the field-guided safe search, the Neural-IRIS regions, and the constrained
diffusion, recording the decoded clean estimate at every step.

    & $py scripts\panel_server.py --device cuda
    & $py scripts\panel_server.py --dump outputs\panel\payload_example.json

JSON contract (the front end in scripts/panel/ reads it):

GET /api/health
    {"ready": bool, "device": str, "error": str|null, "switch_t": int,
     "num_timesteps": int, "guidance_steps": int, "constrained_steps": int,
     "constrained_timesteps": [int], "model": str, "map_size_m": float,
     "resolution_m": float}

GET /api/map?mid=233
    {"mid": int, "width": int, "height": int, "resolution_m": float,
     "map_size_m": float, "blocked_b64": base64 of uint8 rows*cols,
     "traj_indices": [int]}

GET /api/random-map?seed=123  (seed is optional)
    Same grid fields as /api/map, with mid=null and a reproducible random_map_seed.

GET /api/traj?mid=233&k=14
    {"mid": int, "k": int, "start_unit": [x, y], "goal_unit": [x, y]}

POST /api/sample  body {"mid": int OR "random_map_seed": int,
                        "start_unit": [x, y], "goal_unit": [x, y],
                        "seed": int|null, "model": "centroid_distilled"|"centroid_ddpm",
                        "search_inflation": bool,   # 默认为 true
                        "alpha": float|null,        # 目标距离权重，缺省用服务端默认
                        "clearance_beta": float|null}  # 净空权重，缺省用服务端默认
    200 {"map": int, "seed": int,
         "guidance_steps": int, "constrained_steps": int, "constrained_timesteps": [int],
         "elapsed_s": float,
         "start_m": [x, y], "goal_m": [x, y],
         "frames": [{"t": int, "n": int, "stage": "guidance"|"gauge",
                     "lambda": float|null, "gate": float,
                     "noise_level": float,          # sqrt(1 - alpha_bar[t]) of the schedule
                     "regions_ready": bool,
                     "points_m": [[x, y], ...],     # clean estimate x0_hat of this step
                     "sample_m": [[x, y], ...]}],   # noisy sample entering this step
         "regions": {"ready_t": int,
                     "polygons": [{"index": int, "kind": str, "centre_m": [x, y],
                                   "radius_m": float, "points_m": [[x, y], ...]}],
                     "ellipses": [{"index": int, "centre_m": [x, y], "a_m": float,
                                   "b_m": float, "theta": float}],
                     "stations_m": [[x, y], ...]},
         "alpha": float, "clearance_beta": float,
         "search": {"path_m": [[x, y], ...], "smoothed_m": [[x, y], ...],
                    "searched_length_m": float, "guide_length_m": float,
                    "guide_wall_hits": int, "status": str,
                    "alpha": float, "clearance_beta": float},
         "final": {"points_m": [[x, y], ...], "wall_hits": int,
                   "inside_fraction": float, "g_median": float},
         "guide": {"points_m": [[x, y], ...], "wall_hits": int},
         "warnings": [str]}
    400 {"error": str} on a malformed request or a start/goal on a wall cell.

GET /api/track?speed=&accel_max=&horizon=
    Replay the last generated plan under the HPIPM MPCC.
    {"rate_hz": float, "dt": float, "path_length_m": float,
     "trail": [[x, y], ...],                        # one point per control step
     "steps": [{"p": [x, y], "v": [vx, vy], "s": float, "e": float,
                "pred": [[x, y], ...]}],            # prediction horizon of that step
     "summary": {"finished": result.finished, "reason": result.reason,
                                      "contour_rms_m": float, "contour_max_m": float,
                 "flight_time_s": float, "solve_ms_mean": float}}

Coordinates: the *_unit fields are in the network's [-1, 1] box, everything else
is in the map frame [0, 10] m with y up (the occupancy row index grows with y).
"""

from __future__ import annotations

import argparse
import base64
import json
from secrets import randbits
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpcc import (Command, ControllerConfig, ControlRequest, Corridor,
                  MPCCController, Polyline, VehicleState)
from safety_diffusion.data import MazeDataset
from safety_diffusion.data.gauge_dataset import trajectory_window
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule, gauge_values
from safety_diffusion.gauge.schedule import GUIDANCE_STEPS, NUM_TIMESTEPS
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISAdapter
from safety_diffusion.sampling.ray_iris_adapter import make_iris_adapter
from safety_diffusion.sampling.regions import (regions_from_guide_detailed,
                                              regions_to_unit_box)
from safety_diffusion.sampling.safe_guide import (inflate_occupancy,
                                                 search_safe_path, simplify_path,
                                                 smooth_path)
from safety_diffusion.training import GaugeSampler
from panel_random_map import obstacle_count, random_obstacle_map

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
"""Base DiPPeR weights; every preset starts from here."""
CENTROID_CHECKPOINT = ROOT / "outputs/gauge_train_160c_centroid_s0p1/gauge_side_branch.pt"
"""Centroid side branch: the full 20 + 80 model."""
CENTROID_DISTILLED_CHECKPOINT = (ROOT
                                  / "outputs/distill_centroid_guide2_constraint8/constrained/full_state.pt")
"""Centroid distillation, 1400-step run: the 2 + 8 accelerated model."""
DEFAULT_MODEL = "centroid_distilled"
MODEL_PRESETS = {
    "centroid_ddpm": ("质心完整版 20+80", GUIDANCE_STEPS,
                      tuple(range(NUM_TIMESTEPS - GUIDANCE_STEPS - 1, -1, -1))),
    "centroid_distilled": ("质心加速版 2+8", 2, (79, 55, 32, 16, 8, 4, 2, 0)),
}
DEFAULT_CLEARANCE_BETA = 0.0
DEFAULT_SEARCH_ALPHA = 0.0
"""Goal-distance weight of the guidance search; 0 keeps only the guidance field."""
"""Obstacle-clearance weight of the guidance search; 0 keeps the search blind to
distance from walls and only the inflated grid keeps the path feasible."""
PANEL_DIR = Path(__file__).resolve().parent / "panel"
RESOLUTION_M = 0.1
MAP_SIZE_M = 10.0
TRAJECTORY_LENGTH = 160
SPIKE_MEDIAN_WINDOW = 5
SPIKE_THRESHOLD_M = 0.02
SWITCH_T = NUM_TIMESTEPS - GUIDANCE_STEPS
TRACK_LAG_TAU = 0.15
LIVE_RATE_HZ = 10.0
"""Control rate of the replay and of the live session."""
CONSTRAINT_MARGIN_DEFAULT = 0.10
REPLAN_INTERVAL_DEFAULT = 0.0
"""Seconds between simulated replans during a track replay; 0 disables them."""
"""Uniform inward offset applied to every corridor facet, in metres."""
DEFAULT_TRACK_SPEED = 0.4
PANEL_SPEED_LIMIT = 10.0
"""First-order lag used to model how PX4's velocity loop follows a setpoint."""
STATIC_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/panel.js": ("panel.js", "application/javascript; charset=utf-8"),
                "/panel.css": ("panel.css", "text/css; charset=utf-8")}


def model_config(model: str) -> Dict[str, Any]:
    if model not in MODEL_PRESETS:
        raise ValueError(f"unknown panel model: {model!r}")
    label, guide_calls, timesteps = MODEL_PRESETS[model]
    return {"model": model, "model_label": label, "guidance_steps": guide_calls,
            "constrained_steps": len(timesteps), "constrained_timesteps": list(timesteps)}


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * (MAP_SIZE_M / 2.0)


def mpcc_config(cruise: float, horizon: int, accel_max: Optional[float] = None):
    return ControllerConfig(horizon=int(horizon), dt=1 / LIVE_RATE_HZ,
                            v_cruise=float(cruise), tau=TRACK_LAG_TAU,
                            v_max=PANEL_SPEED_LIMIT, c_max=PANEL_SPEED_LIMIT,
                            nu_max=PANEL_SPEED_LIMIT,
                            a_max=4.0 if accel_max is None else float(accel_max))


def plan_update(plan, margin, identifier):
    tube = Corridor(plan["arc_length"], plan["regions"], margin)
    return ControlRequest(Command.UPDATE, plan["trajectory_m"], tube, identifier)


def control_step(controller, position, velocity, yaw, request):
    state = VehicleState(np.r_[position, 0.], np.r_[velocity, 0.], yaw)
    result = controller.step(state, request)
    if not result.command_valid:
        raise RuntimeError(f"MPCC 无有效指令 {result.reason} {result.debug.detail}")
    return result


def switch_overlay(debug):
    """Where a switch is stopping, before display decimation."""
    if debug.mode != "BRAKING":
        return None
    xy = debug.predicted_positions.T.round(4)
    return {"stop": xy[-1].tolist(), "cause": debug.direct_reject_reason,
            "left": None if debug.remaining_old_path_length is None
            else round(float(debug.remaining_old_path_length), 3),
            "need": None if debug.estimated_stopping_distance is None
            else round(float(debug.estimated_stopping_distance), 3)}


def advance(position, velocity, yaw, result, cfg):
    command = result.velocity[:2]
    return (position + cfg.d * velocity + cfg.e * command,
            cfg.alpha * velocity + cfg.b * command,
            yaw + cfg.dt * result.yaw_rate)


def contour_error(path, position, progress):
    point, _, normal = path.pose(progress)
    return float(normal @ (position - point))


def metres_to_unit(points_m: np.ndarray) -> np.ndarray:
    """Panel metres [0, 10] to the network's unit box; inverse of to_metres."""
    return np.asarray(points_m, dtype=np.float64) * (2.0 / MAP_SIZE_M) - 1.0


def unit_from_dataset(points_m: np.ndarray) -> np.ndarray:
    """Dataset metres [-5, 5] to the network's unit box: the map is 10 m wide."""
    return np.asarray(points_m, dtype=np.float64) * (2.0 / MAP_SIZE_M)


def jsonable(value: Any) -> Any:
    """numpy to plain python; non-finite floats become null (JSON has no NaN)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(float(value)) else round(float(value), 6)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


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
        self.samplers: Dict[str, GaugeSampler] = {}
        self.ready = False
        self.error: Optional[str] = None
        self.last_plan: Optional[Dict[str, Any]] = None
        self.last_request: Optional[Dict[str, Any]] = None
        self.last_live = None
        self._run_lock = threading.Lock()

    def load(self) -> None:
        try:
            torch.set_num_threads(2)
            self.dataset = MazeDataset()
            # Match the evaluated search and region construction.
            self.adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device=self.device)
            self._alphas = diffusion_schedule()["alphas_cumprod"]
            self._sampler_for(DEFAULT_MODEL)
            self.ready = True
            print("model ready on %s" % self.device, flush=True)
        except Exception as exc:  # keep the server alive so the page can show it
            self.error = "%s: %s" % (type(exc).__name__, exc)
            traceback.print_exc()

    def _sampler_for(self, model: str) -> GaugeSampler:
        if model not in self.samplers:
            config = model_config(model)
            policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=self.device)
            if model == "centroid_distilled":
                state = torch.load(CENTROID_DISTILLED_CHECKPOINT, map_location="cpu", weights_only=True)
                policy.load_state_dict(state, strict=True)
            else:
                policy.load_side_branch(CENTROID_CHECKPOINT)
            policy.to(self.device).eval()
            self.samplers[model] = GaugeSampler(
                policy, alphas_cumprod=self._alphas, device=self.device,
                on_inverse_failure="mark", guidance_steps=config["guidance_steps"],
                constrained_steps=config["constrained_steps"],
                constrained_timesteps=config["constrained_timesteps"],
                **({"constrained_noise_scale": 0.0} if model == "centroid_ddpm" else {}))
        return self.samplers[model]

    # -- read-only endpoints -------------------------------------------------
    @staticmethod
    def _grid_payload(blocked: np.ndarray) -> Dict[str, Any]:
        height, width = blocked.shape
        return {"width": int(width), "height": int(height),
                "resolution_m": RESOLUTION_M, "map_size_m": MAP_SIZE_M,
                "blocked_b64": base64.b64encode(blocked.tobytes()).decode("ascii")}

    def map_payload(self, mid: int) -> Dict[str, Any]:
        blocked = np.asarray(self.dataset.blocked(mid), dtype=np.uint8)
        indices = [k for k in range(100)
                   if (Path(self.dataset.data_dir) / ("maze_%d_traj_%d.npy" % (mid, k))).is_file()]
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
        points = np.asarray(self.dataset.trajectory(int(mid), int(k)), dtype=np.float64)
        window = trajectory_window(points, TRAJECTORY_LENGTH, start=0)
        return {"mid": int(mid), "k": int(k),
                "total_points": int(points.shape[0]),
                "window_points": int(window.shape[0]),
                "start_unit": jsonable(unit_from_dataset(window[0])),
                "goal_unit": jsonable(unit_from_dataset(window[-1]))}

    # -- the sample ----------------------------------------------------------
    def sample(self, mid: Optional[int], start_unit, goal_unit, seed: Optional[int],
               model: str = DEFAULT_MODEL, *,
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
            blocked = np.asarray(self.dataset.blocked(mid))
            condition = self.dataset.condition_image(mid)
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
            sampler = self._sampler_for(model)
            started = time.perf_counter()
            result = sampler.sample(image=image, start=start, goal=goal,
                                         region_provider=provider, seed=seed,
                                         record_steps=True)
            elapsed = time.perf_counter() - started

        # kept so a track replay can replan from the vehicle to the same goal
        settings = {"mid": mid, "goal_unit": np.asarray(goal_unit, dtype=np.float64),
                             "seed": seed, "model": model,
                             "random_map_seed": random_map_seed,
                             "search_inflation": bool(search_inflation),
                             "accumulated_field": bool(accumulated_field),
                             "alpha": float(alpha), "clearance_beta": float(clearance_beta)}
        warnings.extend(self._region_warnings(trace, start_unit, goal_unit, result))
        payload = self._payload(mid, seed, start_unit, goal_unit, result, trace, elapsed, warnings,
                             model, blocked, random_map_seed,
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
        trajectory = np.asarray(plan["trajectory_m"], dtype=float)
        constraint_margin = float(CONSTRAINT_MARGIN_DEFAULT if margin is None else margin)
        update = plan_update(plan, constraint_margin, 0)
        cruise = float(DEFAULT_TRACK_SPEED if speed is None else speed)
        rate = LIVE_RATE_HZ
        config = mpcc_config(cruise, 30 if horizon is None else horizon, accel_max)
        path = Polyline(trajectory)
        controller = MPCCController(config)

        position = trajectory[0].copy()
        velocity = np.zeros(2)
        progress = 0.0
        yaw = 0.0
        steps = []
        trail = [position.round(4).tolist()]
        contours = []
        solves = []
        clearances = []
        corridor_used = []
        holding = False
        failed_steps = 0
        pending = None
        stopping = False
        replan_requests = set()
        replan_interval = float(REPLAN_INTERVAL_DEFAULT if replan_s is None else replan_s)
        next_replan = replan_interval
        swaps = []
        jumps = []
        replan_warnings: List[str] = []
        latest_regions = None
        previous_command = None
        for index in range(6000):
            swapped = 0
            if (not stopping and replan_interval > 0.0 and index * config.dt >= next_replan
                    and index > 5 and path.length - progress > 0.6
                    and settings is not None):
                next_replan = index * config.dt + replan_interval
                # a real replan: the vehicle's current position becomes the start, the
                # goal is the one the last plan was generated for
                request = dict(settings)
                goal_unit = (metres_to_unit(replan_goal) if replan_goal is not None
                             else request["goal_unit"])
                try:
                    candidate = {}
                    payload = self.sample(request["mid"], metres_to_unit(position),
                                          goal_unit, request["seed"],
                                          model=request["model"],
                                          random_map_seed=request["random_map_seed"],
                                          search_inflation=request["search_inflation"],
                                          accumulated_field=request["accumulated_field"],
                                          alpha=request["alpha"],
                                          clearance_beta=request["clearance_beta"], plan_out=candidate)
                except Exception as exc:
                    replan_warnings.append("重规划失败：%s" % exc)
                else:
                    replan_warnings.extend(payload.get("warnings") or [])
                    hits = int(payload["final"]["wall_hits"])
                    if hits > 0:
                        replan_warnings.append("重规划结果穿墙 %d 点，继续跟旧路径" % hits)
                    else:
                        update = plan_update(candidate, constraint_margin, index)
            request = update or ControlRequest(Command.HOVER if holding else Command.CONTINUE)
            started = time.perf_counter()
            result = control_step(controller, position, velocity, yaw, request)
            solves.append(time.perf_counter() - started)
            debug = result.debug
            stopping = debug.mode == "BRAKING"
            attempt = update
            if update is not None:
                update = None
                if not result.success and debug.pending_path_id == attempt.trajectory_id:
                    # The controller brakes, stops and retries the trajectory once (5.1).
                    pending, attempt = attempt, None
                    replan_warnings.append(f"换路未接入，先沿旧轨迹停稳 {result.reason}")
                elif not result.success:
                    attempt = None
                    if not index:
                        raise ValueError(f"MPCC 拒绝初始路径 {result.reason} {debug.detail}")
                    replan_warnings.append(f"换路被拒绝 {result.reason}")
            if pending is not None and result.success and debug.active_path_id == pending.trajectory_id:
                attempt, pending = pending, None
            if attempt is not None and index:
                path = Polyline(attempt.trajectory)
                holding = False
                swapped = 1
                latest_regions = payload.get("regions")
                swaps.append({"step": index, "p": position.round(4).tolist(),
                              "s": round(debug.measured_progress, 4),
                              "points": len(attempt.trajectory)})
            if result.replan_request is not None and result.replan_request.request_id not in replan_requests:
                replan_requests.add(result.replan_request.request_id)
                replan_warnings.append(f"控制器停稳后请求重新规划 {result.replan_request.reason}")
            progress = debug.measured_progress
            error = contour_error(path, position, progress)
            contours.append(error)
            position, velocity, yaw = advance(position, velocity, yaw, result, config)
            trail.append(position.round(4).tolist())
            clearance = debug.min_corridor_margin
            clearances.append(clearance)
            corridor_used.append(debug.geometry_verified)
            command = result.velocity[:2]
            if swapped and previous_command is not None:
                jumps.append(float(np.linalg.norm(command - previous_command)))
            previous_command = command
            steps.append({"p": trail[-1], "v": command.round(4).tolist(),
                          "s": round(progress, 4), "e": round(error, 4),
                          "c": round(clearance, 4), "on": debug.geometry_verified,
                          "a": float(debug.predicted_states[7, 1]) if debug.virtual_progress is not None else 0.,
                          "w": swapped, "reason": result.reason,
                          "stopping": stopping, "retried": debug.retried_from_stop,
                          "mode": debug.mode, "hold": debug.hold_reason,
                          "switch": switch_overlay(debug),
                          "pred": debug.predicted_positions[:, ::1 if debug.mode != "TRACKING" else 2].T.round(4).tolist()})
            if stopping:
                continue
            busy = debug.mode == "REPLANNING"
            failed_steps = 0 if result.success or busy else failed_steps + 1
            if failed_steps >= config.goal_confirm_steps and np.linalg.norm(velocity) < .01:
                replan_warnings.append(f"无法继续跟踪 {result.reason} {debug.detail}")
                break
            if result.finished or (busy and np.linalg.norm(velocity) < .01):
                break
        contours = np.asarray(contours)
        clearance_trace = np.asarray(clearances if clearances else [np.inf])
        return jsonable({"rate_hz": rate, "dt": config.dt, "speed": cruise,
                         "path_length_m": round(path.length, 3),
                         "margin_m": round(constraint_margin, 4),
                         "trail": trail,
                         "swaps": swaps,
                         "regions": latest_regions,
                         "steps": steps,
                         "summary": {"finished": result.finished, "reason": result.reason,
                                      "contour_rms_m": round(float(np.sqrt(np.mean(contours ** 2))), 4),
                                      "contour_max_m": round(float(np.max(np.abs(contours))), 4),
                                      "flight_time_s": round(len(steps) * config.dt, 2),
                                      "clear_min_m": round(float(clearance_trace.min()), 4),
                                      "violation_steps": int((clearance_trace < -config.residual_tol).sum()),
                                      "constraint_off_fraction": round(
                                          float(1.0 - np.mean(corridor_used)) if corridor_used else 0.0, 4),
                                      "replans": len(swaps),
                                      "replan_requests": len(replan_requests),
                                      "modes": sorted({step["mode"] for step in steps}),
                                      "swap_jump_max_mps": round(float(max(jumps)), 4) if jumps else 0.0,
                                      "replan_warnings": replan_warnings,
                                      "replan_goal_m": (None if replan_goal is None
                                                        else np.round(replan_goal, 3).tolist()),
                                      "corridor_active_fraction": round(
                                          float(np.mean(corridor_used)) if corridor_used else 0.0, 4),
                                      "solve_ms_mean": round(1000.0 * float(np.mean(solves)), 3)}})

    # -- real time -----------------------------------------------------------
    def live_start(self, start_m, goal_m, speed: Optional[float] = None,
                   margin: Optional[float] = None, horizon: Optional[int] = None,
                   mid=None, random_map_seed=None) -> Dict[str, Any]:
        """Start a real-time run: plan once, then keep replanning on demand."""
        self.live_stop()
        session = LiveSession(self,
                              speed=float(DEFAULT_TRACK_SPEED if speed is None else speed),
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
            **model_config(model),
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


LIVE_MIN_REMAINING_M = 0.6


class LiveSession:
    """A real-time run: the MPC ticks while the planner re-plans on demand.

    Nothing is precomputed. The control thread advances a simulated quadrotor with the
    same first order velocity lag the replay uses, and a planner worker regenerates the
    path from the current position whenever a goal arrives. The client polls the
    snapshot method instead of receiving a recording.
    """

    def __init__(self, core, speed: float, margin: float, horizon: int,
                 mid=None, random_map_seed=None) -> None:
        self.core = core
        self.speed = float(speed)
        self.margin = float(margin)
        self.horizon = int(horizon)
        self.mid = mid
        self.random_map_seed = random_map_seed
        self.dt = 1.0 / LIVE_RATE_HZ
        self._candidate = None
        self._deferred = None
        self._stopping = False
        self._path = None
        self._holding = False
        self._generation = 0
        self._reason = None
        self._switch = None
        self._mode = "TRACKING"
        self._hold_reason = None
        self._pending = None
        self._replan_request = None
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._planner: Optional[threading.Thread] = None
        self._controller = None
        self._config = None
        self._position = np.zeros(2)
        self._velocity = np.zeros(2)
        self._progress = 0.0
        self._path_length = 0.0
        self._yaw = 0.0
        self._goal_m: Optional[np.ndarray] = None
        self._pending_goal: Optional[np.ndarray] = None
        self._trail: List[List[float]] = []
        self._prediction: List[List[float]] = []
        self._regions = None
        self._regions_version = 0
        self._replans = 0
        self._swaps: List[Dict[str, Any]] = []
        self._contours: List[float] = []
        self._ticks = 0
        self._status = "空闲"
        self._log: List[Dict[str, Any]] = []
        self._auto_replans = 0
        self._last_auto_replan = 0.0

    def start(self, start_m, goal_m) -> None:
        self._prepare()
        with self._lock:
            self._position = np.asarray(start_m, dtype=np.float64).reshape(2)
            self._auto_replans = 0
            self._goal_m = np.asarray(goal_m, dtype=np.float64).reshape(2)
            self._velocity = np.zeros(2)
            self._progress = 0.0
            self._trail = [self._position.round(4).tolist()]
            self._status = "规划中"
            self._queue_plan()
        self._thread = threading.Thread(target=self._loop, name="live-control", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._lock:
            self._status = "已停止"

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop.is_set()

    def set_speed(self, speed: float) -> None:
        """Change the cruise speed of a running session without stopping it."""
        speed = float(speed)
        if not np.isfinite(speed) or speed <= 0.0:
            raise ValueError("speed must be positive")
        with self._lock:
            self._controller.set_cruise_speed(speed)
            self.speed = speed
            self._config = self._controller.cfg

    def request_goal(self, goal_m) -> None:
        with self._lock:
            if self._stopping:
                # Hold until the newest planner output arrives, cancelling a stale retry.
                self._deferred = None
                self._stopping = False
                self._holding = True
            self._auto_replans = 0
            self._goal_m = np.asarray(goal_m, dtype=np.float64).reshape(2)
            self._status = "规划中"
            self._queue_plan()

    def _prepare(self) -> None:
        if not np.isfinite(self.margin) or self.margin < 0:
            raise ValueError("margin must be non-negative")
        self._config = mpcc_config(self.speed, self.horizon)
        self._controller = MPCCController(self._config)

    def _queue_plan(self) -> None:
        with self._lock:
            if self._goal_m is None or self._stop.is_set():
                return
            self._generation += 1
            self._candidate = None
            self._pending_goal = self._goal_m.copy()
            if self._planner is None:
                self._planner = threading.Thread(target=self._plan_worker, name="live-planner",
                                                 daemon=True)
                self._planner.start()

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

    def _plan_worker(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                goal = self._pending_goal
                start = self._position.copy()
                self._pending_goal = None
                generation = self._generation
                if goal is None:
                    self._planner = None
                    return
            plan = {}
            request = self._plan_request()
            try:
                payload = self.core.sample(
                    request.get("mid"), metres_to_unit(start), metres_to_unit(goal),
                    request.get("seed"),
                    model=request.get("model", DEFAULT_MODEL),
                    random_map_seed=request.get("random_map_seed"),
                    search_inflation=request.get("search_inflation", True),
                    accumulated_field=request.get("accumulated_field", False),
                    alpha=request.get("alpha"),
                    clearance_beta=request.get("clearance_beta"), plan_out=plan)
            except Exception as exc:
                with self._lock:
                    if generation == self._generation:
                        self._status = "重规划失败：%s" % exc
                continue
            final = payload.get("final") or {}
            points = final.get("points_m") or []
            hits = int(final.get("wall_hits", 0))
            inside = final.get("inside_fraction")
            end = np.asarray(points[-1], dtype=np.float64) if points else None
            miss = None if end is None else float(np.linalg.norm(end - goal))
            reasons = []
            if hits:
                reasons.append("压墙 %d 点" % hits)
            if inside is not None and float(inside) < 0.9:
                reasons.append("区内比例 %.2f" % float(inside))
            if miss is None:
                reasons.append("没有轨迹")
            elif miss > 1.0:
                reasons.append("终点距目标 %.2f m" % miss)
            if reasons:
                reason = "，".join(reasons)
                self._record(start, goal, payload, adopted=False, reason=reason)
                with self._lock:
                    if generation == self._generation:
                        self._status = "重规划结果不可用（%s），保持当前路径" % reason
                continue
            try:
                update = plan_update(plan, self.margin, generation)
            except (KeyError, ValueError, TypeError) as exc:
                self._record(start, goal, payload, False, str(exc))
                with self._lock:
                    if generation == self._generation:
                        self._status = f"走廊无效 {exc}"
                continue
            with self._lock:
                if generation == self._generation and not self._stop.is_set():
                    self._candidate = (update, payload, start, goal)

    def _record(self, start_m, goal_m, payload: Dict[str, Any], adopted: bool,
                reason: str = "") -> None:
        """Keep what each replan asked for and returned, so a stall can be explained."""
        final = payload.get("final") or {}
        points = final.get("points_m") or []
        end = points[-1] if points else None
        length = None
        if len(points) > 1:
            arr = np.asarray(points, dtype=np.float64)
            length = float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))
        entry = {
            "start_m": np.round(np.asarray(start_m, dtype=np.float64), 2).tolist(),
            "goal_m": np.round(np.asarray(goal_m, dtype=np.float64), 2).tolist(),
            "path_m": None if length is None else round(length, 2),
            "end_m": None if end is None else [round(float(end[0]), 2),
                                               round(float(end[1]), 2)],
            "goal_miss_m": None if end is None else round(
                float(np.linalg.norm(np.asarray(end, dtype=np.float64) - goal_m)), 2),
            "search_status": (payload.get("search") or {}).get("status"),
            "adopted": bool(adopted),
            "reason": reason,
        }
        with self._lock:
            self._log.append(entry)
            self._log = self._log[-12:]

    def _tick(self):
        """Called under the session lock. Only this thread advances the controller."""
        candidate, self._candidate = self._candidate, None
        if candidate is None and self._path is None and not self._holding:
            return
        start = goal = payload = None
        if candidate is not None:
            self._deferred = None
            request, payload, start, goal = candidate
        else:
            request = ControlRequest(Command.HOVER if self._holding else Command.CONTINUE)
        try:
            result = control_step(self._controller, self._position, self._velocity, self._yaw, request)
        except RuntimeError as exc:
            if candidate:
                self._record(start, goal, payload, False, str(exc))
            self._prediction = []
            self._switch = None
            self._reason = self._controller.last_debug.reason
            raise
        debug = result.debug
        self._reason = result.reason
        self._mode, self._hold_reason = result.mode, debug.hold_reason
        self._switch = switch_overlay(debug)
        self._stopping = debug.mode == "BRAKING"
        if candidate is not None and not result.success:
            if debug.pending_path_id == request.trajectory_id:
                # The controller owns this switch now: it brakes, stops, retries once.
                self._pending = candidate
            self._record(start, goal, payload, False, f"{result.reason} {debug.detail}".strip())
        if (self._pending is not None and result.success
                and debug.active_path_id == self._pending[0].trajectory_id):
            update, payload, start, goal = self._pending
            self._pending = None
            self._adopt(update, payload, debug)
            self._record(start, goal, payload, True, "停稳后接入")
        elif candidate is not None and result.success:
            update = candidate[0]
            self._adopt(update, payload, debug)
            self._record(start, goal, payload, True, "")
        if result.replan_request is not None:
            self._ask_replan(result.replan_request)
        self._status = self._status_text(result, debug)
        if self._path is not None:
            self._progress = debug.measured_progress
            self._contours.append(contour_error(self._path, self._position, self._progress))
        stride = 1 if debug.mode != "TRACKING" else 2
        self._prediction = debug.predicted_positions[:, ::stride].T.round(4).tolist()
        self._position, self._velocity, self._yaw = advance(
            self._position, self._velocity, self._yaw, result, self._config)
        self._trail.append(self._position.round(4).tolist())
        self._ticks += 1

    def _adopt(self, update, payload, debug) -> None:
        """Take the accepted trajectory as the one the live session follows."""
        self._path = Polyline(update.trajectory)
        self._path_length = self._path.length
        self._regions = payload.get("regions")
        self._regions_version += 1
        self._replans += 1
        self._holding = False
        self._swaps.append({"step": self._ticks, "p": self._position.round(4).tolist(),
                            "s": round(debug.measured_progress, 4)})

    def _ask_replan(self, event) -> None:
        """The controller stopped and asks for a new trajectory from rest (section 6)."""
        if event.request_id == self._replan_request:
            return
        self._replan_request = event.request_id
        self._pending = None
        self._record(event.current_position, self._goal_m, {}, False,
                     f"控制器请求重新规划 {event.reason}")
        self._queue_plan()

    def _status_text(self, result, debug) -> str:
        if result.mode == "BRAKING":
            need = debug.estimated_stopping_distance
            left = debug.remaining_old_path_length
            if need is not None and left is not None:
                return f"沿旧轨迹制动，还需 {need:.2f} m，旧轨迹剩 {left:.2f} m"
            return "沿旧轨迹制动"
        if result.mode == "REPLANNING" or debug.hold_reason == "WAIT_REPLAN":
            return "已停稳，等待重新规划"
        if debug.hold_reason == "SWITCH_STOPPED":
            cause = debug.direct_reject_reason or ""
            return f"已停稳，重试接入 {cause}".strip()
        if debug.hold_reason == "BRAKE_INFEASIBLE":
            return "制动不可行，旧走廊内悬停"
        if debug.hold_reason == "USER_HOVER":
            return "手动悬停"
        if debug.hold_reason == "GOAL_FINISHED":
            miss = None if self._goal_m is None else float(np.linalg.norm(self._position - self._goal_m))
            if miss is not None and miss > 0.5:
                self._maybe_auto_replan()
                return f"路径已走完，距目标 {miss:.2f} m"
            return "已到达目标"
        if result.success:
            return "跟踪中"
        return f"{result.reason} {debug.detail}".strip()

    def _maybe_auto_replan(self) -> None:
        """Ask for a fresh plan when the current one ran out short of the goal.

        Rate limited so a planner that keeps answering with a short path cannot spin.
        """
        now = time.perf_counter()
        with self._lock:
            if now - self._last_auto_replan < 2.0 or self._auto_replans >= 5:
                return
            self._last_auto_replan = now
            self._auto_replans += 1
        self._queue_plan()

    def _set_status(self, text: str) -> None:
        with self._lock:
            self._status = text

    def _loop(self) -> None:
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                with self._lock:
                    self._tick()
            except Exception as exc:
                self._set_status("控制求解失败：%s" % exc)
                self._stop.set()
                break
            elapsed = time.perf_counter() - started
            time.sleep(max(0.0, self.dt - elapsed))

    def snapshot(self, since: int = 0, regions_since: int = -1) -> Dict[str, Any]:
        with self._lock:
            trail = self._trail[int(since):] if since >= 0 else []
            contours = np.asarray(self._contours if self._contours else [0.0])
            payload = {
                "running": self.running(),
                "stopping_for_update": self._stopping,
                "mode": self._mode, "hold_reason": self._hold_reason, "switch": self._switch,
                "controller": "mpcc.MPCCController", "reason": self._reason,
                "status": self._status,
                "dt": self.dt,
                "speed": self.speed,
                "cruise_speed": self.speed,
                "margin_m": self.margin,
                "goal_m": None if self._goal_m is None else self._goal_m.round(3).tolist(),
                "position": self._position.round(4).tolist(),
                "velocity": self._velocity.round(3).tolist(),
                "prediction": self._prediction,
                "trail": trail,
                "trail_total": len(self._trail),
                "progress": round(float(self._progress), 3),
                "replans": self._replans,
                "swaps": self._swaps,
                "regions_version": self._regions_version,
                "goal_distance_m": (None if self._goal_m is None else round(
                    float(np.linalg.norm(self._position - self._goal_m)), 2)),
                "path_remaining_m": round(max(self._path_length - self._progress, 0.0), 2),
                "log": self._log[-6:],
                "metrics": {"contour_rms_m": round(float(np.sqrt(np.mean(contours ** 2))), 3),
                            "ticks": self._ticks},
            }
            if regions_since != self._regions_version and self._regions is not None:
                payload["regions"] = self._regions
        return jsonable(payload)


class PanelServer(ThreadingHTTPServer):
    """Refuse a second instance on the same port.

    HTTP server classes set allow_reuse_address, and on Windows that lets a
    second process bind a port that is already listening. Both then accept
    requests at random, so an edited module can be shadowed by a stale process
    that still holds the old code. Telling the operator it is taken is better.
    """

    allow_reuse_address = False


class PanelHandler(BaseHTTPRequestHandler):
    core: PanelCore
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # keep the console for milestones
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path in STATIC_FILES:
                name, content_type = STATIC_FILES[parsed.path]
                path = PANEL_DIR / name
                if not path.is_file():
                    self._json(404, {"error": "missing static file %s" % path})
                    return
                self._send(200, path.read_bytes(), content_type)
                return
            if parsed.path == "/api/health":
                self._json(200, {"ready": bool(self.core.ready), "controller": "mpcc.MPCCController",
                                 "brake_decel": ControllerConfig().brake_decel,
                                 "stop_speed_threshold": ControllerConfig().stop_speed_threshold,
                                 "stop_confirm_cycles": ControllerConfig().stop_confirm_cycles,
                                 "device": self.core.device,
                                 "error": self.core.error,
                                 "switch_t": SWITCH_T,
                                 "num_timesteps": NUM_TIMESTEPS,
                                 **model_config(DEFAULT_MODEL),
                                 "models": [model_config(key) for key in MODEL_PRESETS],
                                 "map_size_m": MAP_SIZE_M,
                                 "resolution_m": RESOLUTION_M})
                return
            if parsed.path == "/api/map":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.map_payload(int(query.get("mid", ["233"])[0])))
                return
            if parsed.path == "/api/random-map":
                seed = query.get("seed", [None])[0]
                self._json(200, self.core.random_map_payload(None if seed is None else int(seed)))
                return
            if parsed.path == "/api/traj":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.traj_payload(int(query.get("mid", ["233"])[0]),
                                                       int(query.get("k", ["14"])[0])))
                return
            if parsed.path == "/api/live":
                since = int(query.get("since", ["0"])[0])
                regions_since = int(query.get("regions_since", ["-1"])[0])
                self._json(200, self.core.live_snapshot(since, regions_since))
                return
            if parsed.path == "/api/track":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                speed = query.get("speed", [None])[0]
                accel = query.get("accel_max", [None])[0]
                horizon = query.get("horizon", [None])[0]
                margin = query.get("margin", [None])[0]
                replan = query.get("replan", [None])[0]
                goal_text = query.get("goal", [None])[0]
                goal = None
                if goal_text:
                    parts = [float(part) for part in goal_text.split(",")]
                    if len(parts) != 2:
                        raise ValueError("goal must be 'x,y' in metres")
                    goal = np.asarray(parts, dtype=np.float64)
                self._json(200, self.core.track(
                    None if speed is None else float(speed),
                    None if accel is None else float(accel),
                    None if horizon is None else int(horizon),
                    None if margin is None else float(margin),
                    None if replan is None else float(replan),
                    goal))
                return
            self._json(404, {"error": "unknown path %s" % parsed.path})
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
        except FileNotFoundError as exc:
            self._json(404, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/sample", "/api/live/start", "/api/live/stop",
                               "/api/live/goal", "/api/live/speed"):
            self._json(404, {"error": "unknown path %s" % parsed.path})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if parsed.path == "/api/live/stop":
                self._json(200, self.core.live_stop())
                return
            if parsed.path == "/api/live/start":
                if not self.core.ready:
                    self._json(503, {"error": "the model is still loading"})
                    return
                self._json(200, self.core.live_start(
                    body["start_m"], body["goal_m"], body.get("speed"), body.get("margin"),
                    body.get("horizon"), body.get("mid"), body.get("random_map_seed")))
                return
            if parsed.path == "/api/live/speed":
                self._json(200, self.core.live_speed(float(body["speed"])))
                return
            if parsed.path == "/api/live/goal":
                self._json(200, self.core.live_goal(
                    np.asarray(body["goal_m"], dtype=np.float64)))
                return
            seed = body.get("seed")
            model = str(body.get("model", DEFAULT_MODEL))
            config = model_config(model)
            for field in ("guidance_steps", "constrained_steps"):
                if body.get(field) is not None and body[field] != config[field]:
                    raise ValueError("step counts are fixed by the selected model; reload the page")
            mid = body.get("mid")
            random_seed = body.get("random_map_seed")
            search_inflation = body.get("search_inflation", True)
            if not isinstance(search_inflation, bool):
                raise ValueError("search_inflation must be a boolean")
            accumulated = body.get("accumulated_field", False)
            if not isinstance(accumulated, bool):
                raise ValueError("accumulated_field must be a boolean")
            alpha = body.get("alpha")
            clearance_beta = body.get("clearance_beta")
            payload = self.core.sample(None if mid is None else int(mid), body["start_unit"],
                                       body["goal_unit"],
                                       None if seed is None else int(seed), model,
                                       random_map_seed=None if random_seed is None else int(random_seed),
                                       search_inflation=search_inflation, accumulated_field=accumulated,
                                       alpha=None if alpha is None else float(alpha),
                                       clearance_beta=(None if clearance_beta is None
                                                       else float(clearance_beta)))
            self._json(200, payload)
        except (KeyError, ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._json(500, {"error": "%s: %s" % (type(exc).__name__, exc)})


def serve(args) -> int:
    core = PanelCore(device=args.device, inflation=args.inflation, stations=args.stations,
                     clearance_beta=args.clearance_beta, alpha=args.alpha)
    PanelHandler.core = core
    try:
        server = PanelServer((args.host, args.port), PanelHandler)
    except OSError as exc:
        print("cannot listen on %s:%d (%s); another panel server is probably still running"
              % (args.host, args.port, exc), file=sys.stderr)
        return 1
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print("panel: http://%s:%d  (loading models in the background)" % (args.host, args.port),
          flush=True)
    core.load()
    if core.error:
        print("model load failed: %s" % core.error, flush=True)
    while True:
        time.sleep(1.0)


def dump(args) -> int:
    core = PanelCore(device=args.device, inflation=args.inflation, stations=args.stations,
                     clearance_beta=args.clearance_beta, alpha=args.alpha)
    core.load()
    if core.error:
        print(core.error, file=sys.stderr)
        return 1
    traj = core.traj_payload(args.map, args.traj)
    payload = core.sample(args.map, traj["start_unit"], traj["goal_unit"], args.seed)
    path = Path(args.dump)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"frames": len(payload["frames"]),
                      "polygons": len(payload["regions"]["polygons"]),
                      "ellipses": len(payload["regions"]["ellipses"]),
                      "final_wall_hits": payload["final"]["wall_hits"],
                      "inside": payload["final"]["inside_fraction"],
                      "warnings": payload["warnings"],
                      "bytes": path.stat().st_size,
                      "wrote": str(path)}, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inflation", type=int, default=3)
    parser.add_argument("--clearance-beta", type=float, default=DEFAULT_CLEARANCE_BETA,
                        help="obstacle-clearance weight of the guidance search; 0 disables it")
    parser.add_argument("--alpha", type=float, default=DEFAULT_SEARCH_ALPHA,
                        help="goal-distance weight of the guidance search; 0 keeps only the field")
    parser.add_argument("--stations", type=int, default=80)
    parser.add_argument("--dump", type=Path, default=None,
                        help="run one sample with the --map/--traj endpoints and write the "
                             "payload to this JSON file instead of serving")
    parser.add_argument("--map", type=int, default=233)
    parser.add_argument("--traj", type=int, default=14)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(f"Panel default: {DEFAULT_MODEL}", flush=True)
    return dump(args) if args.dump else serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
