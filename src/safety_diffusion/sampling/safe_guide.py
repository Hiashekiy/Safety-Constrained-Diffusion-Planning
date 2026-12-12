"""Turn a possibly colliding guide trajectory into a collision-free one.

The sampler's guidance phase hands over a clean trajectory estimate that is free
to cross walls. This module searches a safe path on the inflated occupancy grid
with `field-guided-search` and feeds that path to the existing region builder,
so the regions no longer need the labelled trajectory.

Frames, all of them fixed by the dataset:
  unit box [-1, 1]  <->  map metres [0, 10]   x_m = 5 * (x_u + 1)
  map metres        <->  pixel (row, col)     col = x_m / 0.1, row = y_m / 0.1
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

RESOLUTION_M = 0.1
MAP_SIZE_M = 10.0
DEFAULT_INFLATION_CELLS = 3
"""0.3 m of clearance: a region built on the path then stays off the walls."""


def _import_field_guided_search():
    """Import the vendored search package without installing it."""
    try:
        from field_guided_search import GuidanceField  # type: ignore
        return GuidanceField
    except ImportError:
        pass
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "third_party" / "field-guided-search" / "src"
        if candidate.is_dir():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            from field_guided_search import GuidanceField  # type: ignore
            return GuidanceField
    raise ImportError("field_guided_search is neither installed nor vendored under third_party")


def inflate_occupancy(blocked: np.ndarray, cells: int = DEFAULT_INFLATION_CELLS) -> np.ndarray:
    """Dilate the obstacles by `cells` cells in the L-infinity metric.

    Repeated 8-connected dilation of radius n equals a square structuring element
    of side 2n+1, which is what "stay 0.3 m away from a wall" means on this grid.
    """
    occ = (np.asarray(blocked) > 0).astype(np.uint8)
    if cells <= 0:
        return occ
    out = occ.copy()
    for _ in range(cells):
        height, width = out.shape
        grown = out.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                # shift without wrapping and without inventing a wall at the border:
                # out-of-map is already handled by the search package
                src = out[max(0, -dr):height - max(0, dr), max(0, -dc):width - max(0, dc)]
                grown[max(0, dr):height - max(0, -dr), max(0, dc):width - max(0, -dc)] |= src
        out = grown
    return out


def unit_to_map_m(points: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) + 1.0) * (MAP_SIZE_M / 2.0)


def map_m_to_unit(points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) * (2.0 / MAP_SIZE_M) - 1.0


def _snap_cell(row: int, col: int, occupancy: np.ndarray, radius: int = 8) -> Tuple[int, int, bool]:
    """Nearest free cell to (row, col) within `radius`, plus whether it moved."""
    height, width = occupancy.shape
    if 0 <= row < height and 0 <= col < width and occupancy[row, col] == 0:
        return row, col, False
    best = None
    for radius_step in range(1, radius + 1):
        for dr in range(-radius_step, radius_step + 1):
            for dc in range(-radius_step, radius_step + 1):
                if max(abs(dr), abs(dc)) != radius_step:
                    continue
                r, c = row + dr, col + dc
                if 0 <= r < height and 0 <= c < width and occupancy[r, c] == 0:
                    distance = dr * dr + dc * dc
                    if best is None or distance < best[0]:
                        best = (distance, r, c)
        if best is not None:
            return best[1], best[2], True
    raise ValueError("no free cell within %d cells of (%d, %d)" % (radius, row, col))


def search_safe_path(blocked: np.ndarray, guide_unit: np.ndarray,
                     inflation_cells: int = DEFAULT_INFLATION_CELLS,
                     alpha: float = 0.0, clearance_beta: float = 0.0,
                     clearance_threshold: float = 3.0,
                     lam: Optional[float] = None, *, field_cost_weight: Optional[float] = None,
                     record_field: bool = False) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Search a collision-free path that follows `guide_unit` loosely.

    `guide_unit` is the guidance-phase estimate in the unit box and may cross
    walls. Returns the path in map metres ([0, 10] frame, (M, 2)) plus a small
    diagnostics dict; the search runs on the inflated grid, so the path keeps
    `inflation_cells` cells of clearance unless no such route exists.
    """
    GuidanceField = _import_field_guided_search()
    guide_m = unit_to_map_m(guide_unit)
    occupancy = inflate_occupancy(blocked, inflation_cells)
    height, width = occupancy.shape

    def to_cell(point_m: np.ndarray) -> Tuple[int, int]:
        col = int(np.floor(point_m[0] / RESOLUTION_M))
        row = int(np.floor(point_m[1] / RESOLUTION_M))
        return min(max(row, 0), height - 1), min(max(col, 0), width - 1)

    guide_cells = np.stack([np.asarray([to_cell(p) for p in guide_m])[:, 0],
                            np.asarray([to_cell(p) for p in guide_m])[:, 1]], axis=1).astype(np.float64)
    start_row, start_col, start_moved = _snap_cell(*to_cell(guide_m[0]), occupancy)
    goal_row, goal_col, goal_moved = _snap_cell(*to_cell(guide_m[-1]), occupancy)

    length_cells = float(np.linalg.norm(np.diff(guide_cells, axis=0), axis=1).sum())
    if lam is None:
        # the package's own recipe: lam * L in cells lands near 1.5
        lam = float(np.clip(1.5 / max(length_cells, 1.0), 0.005, 0.05))

    field = GuidanceField(occupancy, lam=lam, weight="quadratic", distance="manhattan",
                          source_method="drop", num_samples=64)
    field.build(guide_cells)
    result = field.search((start_row, start_col), (goal_row, goal_col), alpha=alpha, gamma=1.0,
                          clearance_beta=clearance_beta, clearance_mode="quadratic_hinge",
                          clearance_threshold=clearance_threshold, field_cost_weight=field_cost_weight)
    info: Dict[str, Any] = {
        "status": result["status"],
        "expanded": int(result["expanded"]),
        "lam": lam,
        "inflation_cells": int(inflation_cells),
        "field_cost_weight": field_cost_weight,
        "start_snapped": bool(start_moved),
        "goal_snapped": bool(goal_moved),
        "search_ms": float(result.get("total_ms", float("nan"))),
    }
    if result["status"] != "success":
        raise RuntimeError("field-guided search failed with status %r" % (result["status"],))

    if record_field:
        info["field_normalised"] = field.normalised()["F_hat"]
        info["search_blocked"] = occupancy
    path_cells = np.asarray(result["path"], dtype=np.float64)
    path_m = np.stack([(path_cells[:, 1] + 0.5) * RESOLUTION_M,
                       (path_cells[:, 0] + 0.5) * RESOLUTION_M], axis=1)
    # The path starts on the snapped cell; the endpoints the sampler enforces are
    # the caller's, so pin them back and let the arc-length resampling absorb it.
    path_m[0] = guide_m[0]
    path_m[-1] = guide_m[-1]
    info["searched_length_m"] = float(np.linalg.norm(np.diff(path_m, axis=0), axis=1).sum())
    info["guide_length_m"] = float(np.linalg.norm(np.diff(guide_m, axis=0), axis=1).sum())
    info["guide_wall_hits"] = int((blocked[np.clip((guide_m[:, 1] / RESOLUTION_M).astype(int), 0, height - 1),
                                            np.clip((guide_m[:, 0] / RESOLUTION_M).astype(int), 0, width - 1)] > 0).sum())
    return path_m, info


def smooth_path(points: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Chaikin corner cutting, so the grid staircase does not reach the stations.

    A searched path is a sequence of 0.1 m cell steps; every step is a corner, and
    stations placed on that polyline inherit the staircase as a zig-zag. Each round
    replaces every segment by two points at 1/4 and 3/4, which keeps the path inside
    the clearance band and removes the cell rhythm after two or three rounds.
    """
    pts = np.asarray(points, dtype=np.float64)
    for _ in range(max(int(iterations), 0)):
        if pts.shape[0] < 3:
            break
        head = pts[:1]
        tail = pts[-1:]
        a = 0.75 * pts[:-1] + 0.25 * pts[1:]
        b = 0.25 * pts[:-1] + 0.75 * pts[1:]
        pts = np.vstack([head, np.stack([a, b], axis=1).reshape(-1, 2), tail])
    return pts


def simplify_path(points: np.ndarray, tolerance_m: float = 0.1) -> np.ndarray:
    """Douglas-Peucker on a grid path, so the stations do not follow cell jitter."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 3:
        return pts.copy()
    keep = np.zeros(pts.shape[0], dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, pts.shape[0] - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi <= lo + 1:
            continue
        a, b = pts[lo], pts[hi]
        segment = b - a
        norm = float(np.hypot(segment[0], segment[1]))
        if norm < 1e-12:
            distances = np.linalg.norm(pts[lo + 1:hi] - a, axis=1)
        else:
            distances = np.abs(np.cross(segment, pts[lo + 1:hi] - a)) / norm
        worst = int(np.argmax(distances))
        if distances[worst] > tolerance_m:
            index = lo + 1 + worst
            keep[index] = True
            stack.extend([(lo, index), (index, hi)])
    return pts[keep]
