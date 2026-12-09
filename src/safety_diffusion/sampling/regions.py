"""Build the 180-region sequence from a guide trajectory.

This is the bridge between the sampler's guide trajectory and the polygon side
branch: 90 uniform stations, one Neural-IRIS prediction each, then the
`A, O, A, ..., A` assembly with unit-box halfspaces.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..geometry.halfspaces import to_unit_box
from ..geometry.regions import RegionSequence, build_region_sequence
from .stations import fixed_count_stations

MAP_SIZE_M = 10.0
RESOLUTION_M = 0.1


def snap_stations_to_free(stations_m: np.ndarray, blocked: np.ndarray, resolution_m: float = RESOLUTION_M,
                          max_cells: int = 3) -> Tuple[np.ndarray, int]:
    """Move stations that sit on a wall cell to the nearest free cell centre.

    The guide trajectory is a coarse estimate and is not guaranteed collision
    free, but a region can only be built around a free centre. Returns the
    repaired stations plus the number that had to move.
    """
    blocked = np.asarray(blocked)
    height, width = blocked.shape
    out = np.array(stations_m, dtype=np.float64, copy=True)
    moved = 0
    for i, station in enumerate(out):
        col = int(np.floor(station[0] / resolution_m))
        row = int(np.floor(station[1] / resolution_m))
        if 0 <= row < height and 0 <= col < width and blocked[row, col] == 0:
            continue
        best = None
        for dr in range(-max_cells, max_cells + 1):
            for dc in range(-max_cells, max_cells + 1):
                r, c = row + dr, col + dc
                if not (0 <= r < height and 0 <= c < width) or blocked[r, c] != 0:
                    continue
                distance = dr * dr + dc * dc
                if best is None or distance < best[0]:
                    best = (distance, r, c)
        if best is None:
            continue
        _, r, c = best
        out[i] = (c * resolution_m - 0.5 * MAP_SIZE_M, r * resolution_m - 0.5 * MAP_SIZE_M)
        moved += 1
    return out, moved


def regions_from_guide(guide_m: np.ndarray, blocked: np.ndarray, adapter,
                       stations: int = 90, length: int = 180,
                       resolution_m: float = RESOLUTION_M,
                       snap: bool = True, on_invalid: str = "raise") -> Tuple[RegionSequence, np.ndarray]:
    """Return the region sequence in metres plus the 90 station positions in metres.

    `guide_m` is the guide trajectory in the dataset world frame (\[-5, 5\] m).
    With `snap=True` stations that land on a wall cell move to the nearest free
    cell centre before the adapter runs; the returned stations are the repaired
    ones.
    """
    stations_m = fixed_count_stations(np.asarray(guide_m, dtype=np.float64) + 0.5 * MAP_SIZE_M, int(stations))
    if snap:
        stations_m, moved = snap_stations_to_free(stations_m, blocked, resolution_m=resolution_m)
    regions = adapter.infer(blocked, stations_m, resolution_m=resolution_m, batch_size=int(stations))
    seq = build_region_sequence(regions, length=length, on_invalid=on_invalid)
    return seq, stations_m - 0.5 * MAP_SIZE_M


def regions_to_unit_box(seq: RegionSequence, map_size_m: float = MAP_SIZE_M):
    """Halfspaces, bias, centre and mask in the [-1, 1] unit box."""
    A, bias, centre = to_unit_box(seq.A, seq.bias, seq.centre, map_size_m=map_size_m)
    return A, bias, centre, seq.mask