"""One cached training/inference sample: map, a 160-point trajectory window and 160 regions.

All geometry is stored in the unit box [-1, 1] that the base DiPPeR network uses.

The trajectory is cut, never resampled: `trajectory_window` takes REGION_LENGTH
consecutive points of the dataset trajectory, which keeps the ~0.05 m step the
official DiPPeR training set uses (`action_horizon=160`). Resampling a whole
trajectory to a fixed point count would change that step, so a trajectory with
too few points is rejected with `TrajectoryTooShortError` instead of stretched.

Guide trajectory policy (kept on purpose at this stage): when no
`guide_trajectory` is passed, the guide *is* the ground-truth window. The
regions are built from that guide and the GT trajectory is simultaneously the
supervision target of the diffusion model. This is the currently adopted GT-guide
strategy, not data leakage, and `diagnostics["guide_is_gt"]` records which guide
was used. Inference instead builds its regions from the predicted guide at t=90.

The Gauge centre of every region is the area centroid of its polygon, so the
reference point is decided by the geometry alone and the guide never enters it.
`centre_rule="chebyshev_guide"` selects the V1 alternative, where the guide enters
only as the stage-2 tie-break point `q` (largest inscribed circle first).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..gauge.mapping import gauge_values
from .traj_map import InvalidMapPairError
from ..geometry.halfspaces import to_unit_box
from ..geometry.regions import (ORIGINAL_REGION_COUNT, REGION_LENGTH, RegionSequence,
                                build_region_sequence)
from ..sampling.stations import fixed_count_stations

MAP_SIZE_M = 10.0
RESOLUTION_M = 0.1
CROP_M = 2.0
PATCH_SIZE = 128


class TrajectoryTooShortError(ValueError):
    """Raised when a trajectory cannot supply a full window of consecutive points."""


def trajectory_window(points: np.ndarray, length: int = REGION_LENGTH,
                      start: int = 0) -> np.ndarray:
    """`length` consecutive points of a trajectory, with the dataset's own step.

    The official DiPPeR training set slices `action_horizon=160` windows out of
    trajectories whose step is about 0.05 m, so the window is cut and never
    resampled. A trajectory that cannot supply the whole window is refused.
    """
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"expected an (N, 2) trajectory, got {points.shape}")
    start = int(start)
    if start < 0:
        raise ValueError(f"window start must be >= 0, got {start}")
    length = int(length)
    if points.shape[0] < start + length:
        raise TrajectoryTooShortError(
            f"trajectory has {points.shape[0]} points; a window of {length} from index "
            f"{start} needs {start + length}"
        )
    return points[start:start + length].copy()


@dataclass
class GaugePolygonSample:
    """Everything the training step and the sampler need for one trajectory."""

    occupancy: np.ndarray          # (H, W, 3) float32 network condition, cost 0..100
    blocked: np.ndarray            # (H, W) uint8 binary occupancy, collision / Neural-IRIS only
    start: np.ndarray              # (2,) unit box, true first GT point
    goal: np.ndarray               # (2,) unit box, true last GT point
    gt_trajectory: np.ndarray      # (160, 2) unit box
    guide_trajectory: np.ndarray   # (M, 2) unit box
    A: np.ndarray                  # (160, M_edges, 2) unit normals
    bias: np.ndarray               # (160, M_edges)
    mask: np.ndarray               # (160, M_edges) bool
    centre: np.ndarray             # (160, 2)
    kinds: List[str]               # per region: original | overlap | terminal_copy
    gt_inside_margin: np.ndarray   # (160,) delta_i = 1 - g_i
    valid_mask: np.ndarray         # (160,) bool
    sample_valid: bool
    stations_m: np.ndarray         # (80, 2) metres, for figures
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.A.shape[0])

    def gauge_code_inputs(self):
        return self.A[None], self.bias[None], self.centre[None], self.mask[None]


def build_gauge_sample(mid: int, traj_index: int, dataset=None, adapter=None,
                       guide_trajectory: Optional[np.ndarray] = None,
                       stations: int = ORIGINAL_REGION_COUNT, crop_m: float = CROP_M,
                       patch_size: int = PATCH_SIZE, device: str = "cpu",
                       window_start: int = 0,
                       centre_rule: Optional[str] = None) -> GaugePolygonSample:
    """Build one sample; `guide_trajectory` is in metres and defaults to the GT window.

    Both the GT and an explicitly passed guide are cut to the same window, so the
    regions are always built along the stretch the GT covers.
    """
    from ..data.maze_dataset import MazeDataset
    from ..sampling.ray_iris_adapter import make_iris_adapter

    dataset = dataset or MazeDataset()
    adapter = adapter or make_iris_adapter(crop_m=crop_m, patch_size=patch_size, device=device)
    blocked, traj_m, pair = dataset.sample(mid, traj_index)
    if pair[3] == "unresolved" or int(pair[2]) > 0:
        raise InvalidMapPairError(
            f"maze_{mid} traj_{traj_index}: pairing status {pair[3]!r} still has "
            f"{int(pair[2])} wall hits on map {int(pair[0])}"
        )
    map_used = int(pair[0])
    condition = dataset.condition_image(map_used)

    window_m = trajectory_window(traj_m, REGION_LENGTH, window_start)
    guide_source = window_m if guide_trajectory is None else np.asarray(guide_trajectory, dtype=np.float64)
    guide_m = trajectory_window(guide_source, REGION_LENGTH, window_start) + 0.5 * MAP_SIZE_M
    stations_m = fixed_count_stations(guide_m, int(stations))
    regions = adapter.infer(blocked, stations_m, resolution_m=RESOLUTION_M, batch_size=int(stations))
    seq: RegionSequence = build_region_sequence(regions, length=REGION_LENGTH,
                                              stations_m=stations_m,
                                              centre_rule=centre_rule)

    gt_m = window_m + 0.5 * MAP_SIZE_M
    A, bias, centre = to_unit_box(seq.A, seq.bias, seq.centre, map_size_m=MAP_SIZE_M)
    gt_unit = gt_m / (0.5 * MAP_SIZE_M) - 1.0
    guide_unit = guide_m / (0.5 * MAP_SIZE_M) - 1.0

    g = gauge_values(gt_unit, centre, A, bias, seq.mask)
    margin = 1.0 - g
    valid_mask = margin > 0.0
    steps = np.linalg.norm(np.diff(window_m, axis=0), axis=1)
    diagnostics = dict(seq.diagnostics)
    diagnostics.update({
        "map_used": map_used,
        "pairing_status": pair[3],
        "wall_hits_own": int(pair[1]),
        "wall_hits_used": int(pair[2]),
        "gt_gauge_max": float(g.max()),
        "gt_invalid_regions": int((~valid_mask).sum()),
        "stations": int(stations),
        "guide_is_gt": bool(guide_trajectory is None),
        "trajectory_points": int(len(traj_m)),
        "window_start": int(window_start),
        "window_length": int(REGION_LENGTH),
        "window_step_mean_m": float(steps.mean()),
        "window_step_max_m": float(steps.max()),
        "window_arc_length_m": float(steps.sum()),
    })

    return GaugePolygonSample(
        occupancy=condition,
        blocked=np.asarray(blocked, dtype=np.uint8),
        start=np.array([gt_unit[0, 0], gt_unit[0, 1]], dtype=np.float64),
        goal=np.array([gt_unit[-1, 0], gt_unit[-1, 1]], dtype=np.float64),
        gt_trajectory=gt_unit,
        guide_trajectory=guide_unit,
        A=A, bias=bias, mask=seq.mask, centre=centre,
        kinds=list(seq.kinds),
        gt_inside_margin=margin,
        valid_mask=valid_mask,
        sample_valid=bool(valid_mask.all()),
        stations_m=stations_m - 0.5 * MAP_SIZE_M,
        diagnostics=diagnostics,
    )


def save_sample(sample: GaugePolygonSample, path: str | Path,
                compressed: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if compressed else np.savez
    saver(
        path,
        occupancy=sample.occupancy,
        blocked=sample.blocked,
        start=sample.start,
        goal=sample.goal,
        gt_trajectory=sample.gt_trajectory,
        guide_trajectory=sample.guide_trajectory,
        A=sample.A,
        bias=sample.bias,
        mask=sample.mask,
        centre=sample.centre,
        kinds=np.asarray(sample.kinds),
        gt_inside_margin=sample.gt_inside_margin,
        valid_mask=sample.valid_mask,
        sample_valid=np.asarray(sample.sample_valid),
        stations_m=sample.stations_m,
        diagnostics=np.asarray([sample.diagnostics], dtype=object),
    )
    return path


def load_sample(path: str | Path) -> GaugePolygonSample:
    with np.load(Path(path), allow_pickle=True) as data:
        diagnostics = data["diagnostics"][0] if "diagnostics" in data else {}
        return GaugePolygonSample(
            occupancy=data["occupancy"],
            blocked=data["blocked"],
            start=data["start"],
            goal=data["goal"],
            gt_trajectory=data["gt_trajectory"],
            guide_trajectory=data["guide_trajectory"],
            A=data["A"],
            bias=data["bias"],
            mask=data["mask"],
            centre=data["centre"],
            kinds=[str(k) for k in data["kinds"]],
            gt_inside_margin=data["gt_inside_margin"],
            valid_mask=data["valid_mask"],
            sample_valid=bool(data["sample_valid"]),
            stations_m=data["stations_m"],
            diagnostics=dict(diagnostics) if isinstance(diagnostics, dict) else {},
        )
