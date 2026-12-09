"""One cached training/inference sample: map, trajectories and 180 regions.

All geometry is stored in the unit box [-1, 1] that the base DiPPeR network uses.
The regions are built from the *guide* trajectory, never from the ground truth,
so the training condition matches what inference will produce.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..gauge.mapping import gauge_values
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

    occupancy: np.ndarray          # (H, W, 3) float32 in {0, 1}
    start: np.ndarray              # (2,) unit box
    goal: np.ndarray               # (2,) unit box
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


def _occupancy_channels(blocked: np.ndarray) -> np.ndarray:
    free = (np.asarray(blocked) == 0).astype(np.float32)
    return np.repeat(free[:, :, None], 3, axis=2)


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
        "map_used": int(pair[0]),
        "pairing_status": pair[3],
        "wall_hits_own": int(pair[1]),
        "gt_gauge_max": float(g.max()),
        "gt_invalid_regions": int((~valid_mask).sum()),
        "stations": int(stations),
        "guide_is_gt": bool(guide_trajectory is None),
    })

    return GaugePolygonSample(
        occupancy=_occupancy_channels(blocked),
        start=np.array([guide_unit[0, 0], guide_unit[0, 1]], dtype=np.float64),
        goal=np.array([guide_unit[-1, 0], guide_unit[-1, 1]], dtype=np.float64),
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


def save_sample(sample: GaugePolygonSample, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        occupancy=sample.occupancy,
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
