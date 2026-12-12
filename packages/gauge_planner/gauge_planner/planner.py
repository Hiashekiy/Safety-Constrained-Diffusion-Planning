"""End-to-end planner: occupancy map plus endpoints in, trajectory plus corridor out.

The chain is the one the model was trained and evaluated with:

1. the frozen DiPPeR network denoises a coarse guide over the first reverse steps;
2. field-guided search repairs that guide into a collision-free path on the
   inflated map (0.3 m by default);
3. Neural-IRIS builds one convex region per station along the repaired path, and
   consecutive regions are intersected to fill the 160 slots of the sequence;
4. the Gauge-constrained side branch finishes the remaining reverse steps inside
   that sequence, so every decoded point lands in its own region.

The Gauge reference centre of every region is its area centroid by default
(`centre_rule="centroid"`); the V1 two-stage Chebyshev rule stays available.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .corridor import Corridor
from .mapio import MAP_SPAN_M, OccupancyMap, load_occupancy
from .paths import (BASE_WEIGHT, ENV_BASE, ENV_FULL, ENV_IRIS, ENV_SIDE, FULL_STATE_WEIGHT,
                    SIDE_WEIGHT, WeightsNotFound, ensure_vendored_paths, resolve_checkpoint,
                    resolve_iris_checkpoint)

ensure_vendored_paths()

import torch  # noqa: E402  (after the vendored sys.path entries exist)

from ._vendor.safety_diffusion.gauge import diffusion_schedule  # noqa: E402
from ._vendor.safety_diffusion.gauge.schedule import NUM_TIMESTEPS  # noqa: E402
from ._vendor.safety_diffusion.models import GaugeDiPPERPolicy  # noqa: E402
from ._vendor.safety_diffusion.sampling.neural_iris_adapter import (  # noqa: E402
    NeuralIRISAdapter, NeuralIRISError)
from ._vendor.safety_diffusion.sampling.regions import (  # noqa: E402
    regions_from_guide_detailed, regions_to_unit_box)
from ._vendor.safety_diffusion.sampling.safe_guide import (  # noqa: E402
    search_safe_path, simplify_path, smooth_path)
from ._vendor.safety_diffusion.training import GaugeSampler  # noqa: E402

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "standard": {"guided_calls": 20, "constrained_steps": None, "constrained_timesteps": None},
    "accelerated": {"guided_calls": 2, "constrained_steps": 8,
                    "constrained_timesteps": (79, 55, 32, 16, 8, 4, 2, 0)},
}
DEFAULT_MODEL = "standard"
CENTRE_RULES = ("centroid", "chebyshev_guide")
TRAJECTORY_LENGTH = 160


class PlanError(RuntimeError):
    """Raised when the inputs cannot produce a plan."""


@dataclass
class PlanResult:
    """What one plan returns: the trajectory, the corridor, and how it was made."""

    trajectory_m: np.ndarray            # (160, 2) metres, world frame
    corridor: Corridor
    guide_m: np.ndarray                 # (160, 2) the guidance-phase estimate, metres
    smoothed_m: np.ndarray              # (k, 2) the searched path the regions were built from
    occupancy: OccupancyMap
    metrics: Dict[str, Any] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    search: Dict[str, Any] = field(default_factory=dict)

    def waypoints(self, step_m: float = 0.2) -> np.ndarray:
        """Arc-length subsample of the trajectory, the form a flight controller wants."""
        points = np.asarray(self.trajectory_m, dtype=np.float64)
        if len(points) == 0:
            return points
        keep = [0]
        for index in range(1, len(points)):
            if np.linalg.norm(points[index] - points[keep[-1]]) >= float(step_m):
                keep.append(index)
        if keep[-1] != len(points) - 1:
            keep.append(len(points) - 1)
        return points[keep]

    def save(self, out_dir: str | Path, preview: bool = True,
             waypoint_step_m: float = 0.2) -> Dict[str, str]:
        """Write trajectory, waypoints, corridor, metrics and a preview PNG."""
        import json

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: Dict[str, str] = {}

        trajectory_path = out / "trajectory.npy"
        np.save(trajectory_path, np.asarray(self.trajectory_m, dtype=np.float64))
        written["trajectory_npy"] = str(trajectory_path)

        csv_path = out / "trajectory.csv"
        rows = ["index,x_m,y_m"]
        rows += [f"{i},{p[0]:.6f},{p[1]:.6f}" for i, p in enumerate(self.trajectory_m)]
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        written["trajectory_csv"] = str(csv_path)

        waypoints = self.waypoints(waypoint_step_m)
        waypoint_path = out / "waypoints.csv"
        rows = ["index,x_m,y_m"]
        rows += [f"{i},{p[0]:.6f},{p[1]:.6f}" for i, p in enumerate(waypoints)]
        waypoint_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        written["waypoints_csv"] = str(waypoint_path)

        written.update(self.corridor.save(out, map_summary=self.occupancy.summary()))

        plan_path = out / "plan.json"
        plan_path.write_text(json.dumps({"config": self.config, "metrics": self.metrics,
                                         "search": self.search,
                                         "map": self.occupancy.summary(),
                                         "waypoints": len(waypoints)},
                                        indent=2, ensure_ascii=False), encoding="utf-8")
        written["plan_json"] = str(plan_path)

        if preview:
            from .viz import preview_plan

            preview_path = out / "preview.png"
            preview_plan(self, preview_path)
            written["preview_png"] = str(preview_path)
        return written


def wall_hits(occupancy: OccupancyMap, points_m: np.ndarray, sample_m: float = 0.05) -> int:
    """Count sampled points of the trajectory that sit in blocked cells or off the map."""
    points = np.asarray(points_m, dtype=np.float64)
    if len(points) == 0:
        return 0
    dense = [points[0]]
    for start, end in zip(points[:-1], points[1:]):
        step = end - start
        count = max(1, int(np.ceil(np.linalg.norm(step) / max(sample_m, 1e-6))))
        dense.extend(start + (np.arange(1, count + 1)[:, None] / count) * step)
    dense = np.asarray(dense, dtype=np.float64)
    return int(sum(0 if occupancy.is_free(point) else 1 for point in dense))


class GaugePlanner:
    """Load the checkpoints once, then plan any number of maps."""

    def __init__(self, device: str = "auto", model: str = DEFAULT_MODEL,
                 centre_rule: str = "centroid", inflation_cells: int = 3,
                 clearance_beta: float = 0.0, alpha: float = 0.0,
                 clearance_threshold: float = 3.0,
                 stations: int = 80, crop_m: float = 2.0, patch_size: int = 128,
                 base_checkpoint: Optional[str | Path] = None,
                 neural_iris_checkpoint: Optional[str | Path] = None,
                 side_checkpoint: Optional[str | Path] = None,
                 full_state_checkpoint: Optional[str | Path] = None,
                 torch_threads: int = 2) -> None:
        if model not in MODEL_PRESETS:
            raise ValueError(f"unknown model {model!r}; expected one of {sorted(MODEL_PRESETS)}")
        if centre_rule not in CENTRE_RULES:
            raise ValueError(f"unknown centre_rule {centre_rule!r}; expected one of {CENTRE_RULES}")
        self.model = str(model)
        self.centre_rule = str(centre_rule)
        self.device = self._resolve_device(device)
        self.inflation_cells = int(inflation_cells)
        self.clearance_beta = float(clearance_beta)
        self.alpha = float(alpha)
        self.clearance_threshold = float(clearance_threshold)
        self.stations = int(stations)
        self.crop_m = float(crop_m)
        self.patch_size = int(patch_size)
        self.torch_threads = int(torch_threads)
        self.base_checkpoint = base_checkpoint
        self.neural_iris_checkpoint = neural_iris_checkpoint
        self.side_checkpoint = side_checkpoint
        self.full_state_checkpoint = full_state_checkpoint
        self._sampler: Optional[GaugeSampler] = None
        self._adapter: Optional[NeuralIRISAdapter] = None
        self._alphas: Optional[np.ndarray] = None
        self.checkpoints: Dict[str, str] = {}

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device in (None, "auto"):
            return "cuda" if torch.cuda.is_available() else "cpu"
        return str(device)

    # -- loading ---------------------------------------------------------------
    def load(self) -> "GaugePlanner":
        """Load the checkpoints now instead of on the first plan."""
        self._ensure_loaded()
        return self

    def _ensure_loaded(self) -> None:
        if self._sampler is not None:
            return
        torch.set_num_threads(max(1, self.torch_threads))
        preset = MODEL_PRESETS[self.model]
        base_path = resolve_checkpoint(BASE_WEIGHT, self.base_checkpoint, ENV_BASE)
        policy = GaugeDiPPERPolicy.from_checkpoint(base_path, device=self.device)
        if self.model == "accelerated":
            state_path = resolve_checkpoint(FULL_STATE_WEIGHT,
                                            self.full_state_checkpoint or self.side_checkpoint,
                                            ENV_FULL)
            payload = torch.load(state_path, map_location="cpu", weights_only=True)
            state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
            policy.load_state_dict(state, strict=True)
            self.checkpoints["full_state"] = str(state_path)
        else:
            side_path = resolve_checkpoint(SIDE_WEIGHT, self.side_checkpoint, ENV_SIDE)
            policy.load_side_branch(side_path)
            self.checkpoints["side_branch"] = str(side_path)
        policy.to(self.device).eval()
        self.checkpoints["base"] = str(base_path)

        iris_path = resolve_iris_checkpoint(self.neural_iris_checkpoint, ENV_IRIS)
        self.checkpoints["neural_iris"] = str(iris_path)
        self._adapter = NeuralIRISAdapter(crop_m=self.crop_m, patch_size=self.patch_size,
                                          model_path=str(iris_path), device="cpu")
        self._alphas = diffusion_schedule()["alphas_cumprod"]
        self._sampler = GaugeSampler(policy, alphas_cumprod=self._alphas, device=self.device,
                                     on_inverse_failure="mark",
                                     guidance_steps=preset["guided_calls"],
                                     constrained_steps=preset["constrained_steps"],
                                     constrained_timesteps=preset["constrained_timesteps"])

    # -- planning --------------------------------------------------------------
    def plan(self, occupancy: OccupancyMap, start_m: Sequence[float], goal_m: Sequence[float],
             seed: Optional[int] = None, record_steps: bool = False) -> PlanResult:
        """Plan a trajectory from `start_m` to `goal_m` inside `occupancy`."""
        self._ensure_loaded()
        start = np.asarray(start_m, dtype=np.float64).reshape(2)
        goal = np.asarray(goal_m, dtype=np.float64).reshape(2)
        self._validate(occupancy, start, goal)

        blocked = np.asarray(occupancy.blocked)
        image = torch.as_tensor(occupancy.condition).permute(2, 0, 1).unsqueeze(0).float()
        start_unit = self._to_unit(occupancy, start)
        goal_unit = self._to_unit(occupancy, goal)
        trace: Dict[str, Any] = {}

        def provider(guide_unit: np.ndarray, _device: Any = None):
            guide = np.asarray(guide_unit[0], dtype=np.float64)
            path_m, info = search_safe_path(blocked, guide,
                                            inflation_cells=int(self.inflation_cells),
                alpha=float(self.alpha), clearance_beta=float(self.clearance_beta),
                clearance_threshold=float(self.clearance_threshold))
            smoothed = simplify_path(smooth_path(path_m, iterations=3), tolerance_m=0.05)
            sequence, stations_m, iris = regions_from_guide_detailed(
                smoothed - 0.5 * MAP_SPAN_M, blocked, self._adapter,
                stations=self.stations, on_invalid="copy_previous",
                centre_rule=self.centre_rule)
            A, bias, centre, mask = regions_to_unit_box(sequence, map_size_m=MAP_SPAN_M)
            trace.update({"path_m": path_m, "smoothed_m": smoothed, "sequence": sequence,
                          "stations_m": stations_m, "iris": iris, "search": info,
                          "units": (A, bias, centre, mask)})
            return A[None], bias[None], centre[None], mask[None]

        started = time.perf_counter()
        try:
            with torch.no_grad():
                sampled = self._sampler.sample(
                    image=image,
                    start=torch.as_tensor(start_unit[None], dtype=torch.float32),
                    goal=torch.as_tensor(goal_unit[None], dtype=torch.float32),
                    region_provider=provider, seed=seed, record_steps=record_steps,
                    length=TRAJECTORY_LENGTH)
        except (NeuralIRISError, ValueError, RuntimeError) as exc:
            # The adapter never invents a fallback region: a station whose predicted
            # region does not contain it is a hard failure, exactly as in the
            # training-data build. The search likewise refuses a guide whose endpoint
            # has no free cell nearby. Both are planning failures, not crashes.
            raise PlanError(
                f"convex region construction failed ({type(exc).__name__}: {exc}). The searched "
                f"path passes too close to a wall for Neural-IRIS to keep the station inside "
                f"its region; move the endpoint, or raise the inflation so the searched path "
                f"keeps more clearance") from exc
        seconds = time.perf_counter() - started

        trajectory_unit = np.asarray(sampled["trajectory"], dtype=np.float64)[0]
        if not np.all(np.isfinite(trajectory_unit)):
            raise PlanError("the sampler marked this sample invalid (inverse map failure); "
                            "try another seed or a start point further from a region boundary")
        trajectory_m = self._to_world(occupancy, trajectory_unit)
        guide_unit = sampled.get("guide")
        guide_m = (self._to_world(occupancy, np.asarray(guide_unit[0], dtype=np.float64))
                   if guide_unit is not None else np.zeros((0, 2)))
        scale = occupancy.scale
        stations_real = ((np.asarray(trace["stations_m"], dtype=np.float64) + 0.5 * MAP_SPAN_M)
                         * scale + np.asarray(occupancy.origin_m, dtype=np.float64))
        corridor = Corridor.from_sequence(trace["sequence"], stations_m=stations_real,
                                          unit_arrays=trace["units"], scale=scale,
                                          origin=occupancy.origin_m)

        inside = corridor.contains(trajectory_m)
        segments = np.linalg.norm(np.diff(trajectory_m, axis=0), axis=1)
        metrics = {
            "inside_fraction": round(float(inside.mean()), 6) if len(inside) else 0.0,
            "inside_points": int(inside.sum()),
            "points": int(len(inside)),
            "wall_hits": wall_hits(occupancy, trajectory_m),
            "length_m": round(float(segments.sum()), 4),
            "max_step_m": round(float(segments.max()) if len(segments) else 0.0, 4),
            "start_error_m": round(float(np.linalg.norm(trajectory_m[0] - start)), 6),
            "goal_error_m": round(float(np.linalg.norm(trajectory_m[-1] - goal)), 6),
            "corridor_regions": len(corridor),
            "corridor_area_median_m2": round(float(np.median([r.area_m2 for r in corridor.regions])), 4),
            "corridor_radius_min_m": round(float(min(r.radius_m for r in corridor.regions)), 4),
            "seconds": round(seconds, 3),
        }
        config = {
            "model": self.model,
            "timesteps": [int(t) for t in self._sampler.timesteps],
            "guidance_steps": MODEL_PRESETS[self.model]["guided_calls"],
            "constrained_steps": int(self._sampler.constrained_steps),
            "centre_rule": self.centre_rule,
            "metres_per_pixel": round(float(occupancy.resolution_m), 6),
            "scale": round(float(scale), 6),
            "inflation_cells": self.inflation_cells,
            "clearance_beta": self.clearance_beta,
            "alpha": self.alpha,
            "stations": self.stations,
            "crop_m": self.crop_m,
            "patch_size": self.patch_size,
            "device": self.device,
            "seed": None if seed is None else int(seed),
            "checkpoints": dict(self.checkpoints),
            "start_m": [round(float(v), 6) for v in start],
            "goal_m": [round(float(v), 6) for v in goal],
        }
        return PlanResult(trajectory_m=trajectory_m, corridor=corridor, guide_m=guide_m,
                          smoothed_m=(np.asarray(trace["smoothed_m"], dtype=np.float64) * scale
                                      + np.asarray(occupancy.origin_m, dtype=np.float64)),
                          occupancy=occupancy, metrics=metrics, config=config,
                          search=dict(trace.get("search") or {}))

    def plan_file(self, map_path: str | Path, start: Sequence[float], goal: Sequence[float],
                  seed: Optional[int] = None, record_steps: bool = False, **map_kwargs: Any) -> PlanResult:
        """`plan` for a PNG/JPG/NPY map on disk."""
        occupancy = load_occupancy(map_path, **map_kwargs)
        return self.plan(occupancy, start, goal, seed=seed, record_steps=record_steps)

    # -- helpers ---------------------------------------------------------------
    def _validate(self, occupancy: OccupancyMap, start: np.ndarray, goal: np.ndarray) -> None:
        if occupancy.height != occupancy.width:
            raise PlanError(f"the planner needs a square map, got {occupancy.blocked.shape}")
        if occupancy.width < 8:
            raise PlanError(f"the map is {occupancy.width} cells wide, too small to plan in")
        for name, point in (("start", start), ("goal", goal)):
            if not occupancy.contains(point):
                raise PlanError(f"{name} {point.tolist()} is outside the map bounds "
                                f"{[round(v, 3) for v in occupancy.bounds]}")
            if not occupancy.is_free(point):
                free, distance = occupancy.nearest_free(point)
                suggestion = ("none within the search radius" if free is None
                              else f"nearest free cell centre {free.round(3).tolist()}, "
                                   f"{distance:.2f} m away")
                raise PlanError(f"{name} {point.round(3).tolist()} sits on a blocked cell; "
                                f"{suggestion}")

    @staticmethod
    def _to_unit(occupancy: OccupancyMap, points_m: Any) -> np.ndarray:
        origin = np.asarray(occupancy.origin_m, dtype=np.float64)
        half = 0.5 * occupancy.span_m
        return (np.asarray(points_m, dtype=np.float64) - origin) / half - 1.0

    @staticmethod
    def _to_world(occupancy: OccupancyMap, points_unit: Any) -> np.ndarray:
        origin = np.asarray(occupancy.origin_m, dtype=np.float64)
        half = 0.5 * occupancy.span_m
        return (np.asarray(points_unit, dtype=np.float64) + 1.0) * half + origin
