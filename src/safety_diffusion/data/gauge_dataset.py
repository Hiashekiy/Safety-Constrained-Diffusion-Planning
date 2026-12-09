"""One cached training/inference sample: map, trajectories and 180 regions.

All geometry is stored in the unit box [-1, 1] that the base DiPPeR network uses.

Guide trajectory policy (kept on purpose at this stage): when no
`guide_trajectory` is passed, the guide *is* the ground-truth trajectory. The
regions are built from that guide and the GT trajectory is simultaneously the
supervision target of the diffusion model. This is the currently adopted GT-guide
strategy, not data leakage, and `diagnostics["guide_is_gt"]` records which guide
was used. Inference instead builds its regions from the predicted guide at t=90.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..gauge.mapping import gauge_values
from .traj_map import InvalidMapPairError
from ..geometry.halfspaces import to_unit_box
from ..geometry.regions import REGION_LENGTH, RegionSequence, build_region_sequence
from ..sampling.stations import fixed_count_stations

MAP_SIZE_M = 10.0
RESOLUTION_M = 0.1
CROP_M = 2.0
PATCH_SIZE = 128


@dataclass
class GaugePolygonSample:
    """Everything the training step and the sampler need for one trajectory."""

    occupancy: np.ndarray          # (H, W, 3) float32 network condition, cost 0..100
    blocked: np.ndarray            # (H, W) uint8 binary occupancy, collision / Neural-IRIS only
    start: np.ndarray              # (2,) unit box, true first GT point
    goal: np.ndarray               # (2,) unit box, true last GT point
    gt_trajectory: np.ndarray      # (180, 2) unit box
    guide_trajectory: np.ndarray   # (M, 2) unit box
    A: np.ndarray                  # (180, M_edges, 2) unit normals
    bias: np.ndarray               # (180, M_edges)
    mask: np.ndarray               # (180, M_edges) bool
    centre: np.ndarray             # (180, 2)
    kinds: List[str]               # per region: original | overlap | terminal_copy
    gt_inside_margin: np.ndarray   # (180,) delta_i = 1 - g_i
    valid_mask: np.ndarray         # (180,) bool
    sample_valid: bool
    stations_m: np.ndarray         # (90, 2) metres, for figures
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.A.shape[0])

    def gauge_code_inputs(self):
        return self.A[None], self.bias[None], self.centre[None], self.mask[None]


def build_gauge_sample(mid: int, traj_index: int, dataset=None, adapter=None,
                       guide_trajectory: Optional[np.ndarray] = None,
                       stations: int = 90, crop_m: float = CROP_M,
                       patch_size: int = PATCH_SIZE, device: str = "cpu") -> GaugePolygonSample:
    """Build one sample; `guide_trajectory` is in metres and defaults to the GT path."""
    from ..data.maze_dataset import MazeDataset
    from ..sampling.neural_iris_adapter import NeuralIRISAdapter

    dataset = dataset or MazeDataset()
    adapter = adapter or NeuralIRISAdapter(crop_m=crop_m, patch_size=patch_size, device=device)
    blocked, traj_m, pair = dataset.sample(mid, traj_index)
    if pair[3] == "unresolved" or int(pair[2]) > 0:
        raise InvalidMapPairError(
            f"maze_{mid} traj_{traj_index}: pairing status {pair[3]!r} still has "
            f"{int(pair[2])} wall hits on map {int(pair[0])}"
        )
    map_used = int(pair[0])
    condition = dataset.condition_image(map_used)

    guide_m = traj_m if guide_trajectory is None else np.asarray(guide_trajectory, dtype=np.float64)
    guide_m = guide_m + 0.5 * MAP_SIZE_M
    stations_m = fixed_count_stations(guide_m, int(stations))
    regions = adapter.infer(blocked, stations_m, resolution_m=RESOLUTION_M, batch_size=int(stations))
    seq: RegionSequence = build_region_sequence(regions, length=REGION_LENGTH)

    gt_m = fixed_count_stations(traj_m + 0.5 * MAP_SIZE_M, REGION_LENGTH)
    A, bias, centre = to_unit_box(seq.A, seq.bias, seq.centre, map_size_m=MAP_SIZE_M)
    gt_unit = gt_m / (0.5 * MAP_SIZE_M) - 1.0
    guide_unit = guide_m / (0.5 * MAP_SIZE_M) - 1.0

    g = gauge_values(gt_unit, centre, A, bias, seq.mask)
    margin = 1.0 - g
    valid_mask = margin > 0.0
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
