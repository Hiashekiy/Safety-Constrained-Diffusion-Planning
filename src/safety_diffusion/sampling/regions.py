"""Build the 160-region sequence from a guide trajectory.

This is the bridge between the sampler's guide trajectory and the polygon side
branch: 80 uniform stations, one Neural-IRIS prediction each, then the
`A, O, A, ..., A` assembly with unit-box halfspaces.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from ..geometry.halfspaces import to_unit_box
from ..geometry.regions import (ORIGINAL_REGION_COUNT, REGION_LENGTH, RegionSequence,
                               RegionValidityError, build_region_sequence)
from .stations import fixed_count_stations

MAP_SIZE_M = 10.0
RESOLUTION_M = 0.1


def snap_stations_to_free(stations_m: np.ndarray, blocked: np.ndarray, resolution_m: float = RESOLUTION_M,
                          max_cells: int = 3) -> Tuple[np.ndarray, int, List[int]]:
    """Move stations that sit on a wall cell to the nearest free cell centre.

    The guide trajectory is a coarse estimate and is not guaranteed collision
    free, but a region can only be built around a free centre. Stations come in
    and go out in the [0, 10] m map frame (`x = col * resolution`,
    `y = row * resolution`), the same frame `NeuralIRISAdapter.infer` uses; a
    moved station is the centre of the nearest free cell. Returns the repaired
    stations, how many had to move, and the indices that could not be repaired
    within `max_cells`. An unrepairable station is never left on the obstacle:
    the caller has to reject the sample.
    """
    blocked = np.asarray(blocked)
    height, width = blocked.shape
    out = np.array(stations_m, dtype=np.float64, copy=True)
    moved = 0
    unrepaired: List[int] = []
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
            unrepaired.append(i)
            continue
        _, r, c = best
        # Stay in the caller's [0, 10] map frame and use the free cell centre, not its
        # lower-left corner: adapter.infer() indexes the map from (0, 0).
        out[i] = ((c + 0.5) * resolution_m, (r + 0.5) * resolution_m)
        moved += 1
    return out, moved, unrepaired


def regions_from_guide_detailed(guide_m: np.ndarray, blocked: np.ndarray, adapter,
                              stations: int = ORIGINAL_REGION_COUNT, length: int = REGION_LENGTH,
                              resolution_m: float = RESOLUTION_M,
                              snap: bool = True, on_invalid: str = "raise"
                              ) -> Tuple[RegionSequence, np.ndarray, List[Any]]:
    """`regions_from_guide` plus the adapter regions, one per station.

    The extra list carries each station's inscribed ellipse (`centre`, `a`, `b`,
    `theta` in metres) so a visualiser can draw the ellipse next to the polygon.
    Building the sequence through this function and through `regions_from_guide`
    is the same computation.
    """
    stations_m = fixed_count_stations(np.asarray(guide_m, dtype=np.float64) + 0.5 * MAP_SIZE_M, int(stations))
    if snap:
        stations_m, moved, unrepaired = snap_stations_to_free(stations_m, blocked, resolution_m=resolution_m)
        if unrepaired:
            raise RegionValidityError(
                f"stations {unrepaired} sit on blocked cells and no free cell was found within the snap radius"
            )
    regions = adapter.infer(blocked, stations_m, resolution_m=resolution_m, batch_size=int(stations))
    seq = build_region_sequence(regions, length=length, on_invalid=on_invalid,
                                stations_m=stations_m, blocked=blocked, resolution_m=resolution_m)
    return seq, stations_m - 0.5 * MAP_SIZE_M, list(regions)


def regions_from_guide(guide_m: np.ndarray, blocked: np.ndarray, adapter,
                       stations: int = ORIGINAL_REGION_COUNT, length: int = REGION_LENGTH,
                       resolution_m: float = RESOLUTION_M,
                       snap: bool = True, on_invalid: str = "raise"
                       ) -> Tuple[RegionSequence, np.ndarray]:
    """Return the region sequence in metres plus the 80 station positions in metres.

    `guide_m` is the guide trajectory in the dataset world frame (\[-5, 5\] m).
    With `snap=True` stations that land on a wall cell move to the nearest free
    cell centre before the adapter runs; the returned stations are the repaired
    ones. A station that cannot be repaired raises, and with
    `on_invalid="copy_previous"` the returned sequence carries `valid=False`
    whenever a copied region could not be verified against its station and the
    map.
    """
    seq, stations, _ = regions_from_guide_detailed(
        guide_m, blocked, adapter, stations=stations, length=length, resolution_m=resolution_m,
        snap=snap, on_invalid=on_invalid)
    return seq, stations


def regions_to_unit_box(seq: RegionSequence, map_size_m: float = MAP_SIZE_M):
    """Halfspaces, bias, centre and mask in the [-1, 1] unit box."""
    A, bias, centre = to_unit_box(seq.A, seq.bias, seq.centre, map_size_m=map_size_m)
    return A, bias, centre, seq.mask

def regions_from_searched_guide(guide_unit, blocked: np.ndarray, adapter, *,
                                inflation_cells: int = 3,
                                stations: int = ORIGINAL_REGION_COUNT,
                                smoothing: int = 3,
                                tolerance_m: float = 0.05,
                                resolution_m: float = RESOLUTION_M):
    """Closed-loop corridor: search a collision-free path, then fit one region per station.

    The guidance output may cross walls, so the search runs on the inflated grid first and the
    corridor is built on the smoothed result. Returns the sequence, the stations in the map
    frame and the search diagnostics.
    """
    from .safe_guide import search_safe_path, simplify_path, smooth_path

    guide_unit = np.asarray(guide_unit, dtype=np.float64).reshape(-1, 2)
    path_m, info = search_safe_path(blocked, guide_unit, inflation_cells=int(inflation_cells))
    smoothed = simplify_path(smooth_path(path_m, iterations=int(smoothing)),
                             tolerance_m=float(tolerance_m))
    seq, stations_m = regions_from_guide(smoothed - 0.5 * MAP_SIZE_M, blocked, adapter,
                                         stations=stations, resolution_m=resolution_m,
                                         on_invalid="copy_previous")
    info["region_source"] = "search"
    return seq, stations_m, info
