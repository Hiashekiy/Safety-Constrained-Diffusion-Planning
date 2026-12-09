"""Station selection along a trajectory."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np


def _find_dir(*names: str) -> Path:
    for parent in Path(__file__).resolve().parents:
        for name in names:
            candidate = parent / name
            if candidate.is_dir():
                return candidate
    raise RuntimeError(f"{names} not found above {Path(__file__).resolve()}")


_ELLIPSE = _find_dir("third_party/pathsafe_ellipse-3.0.0", "pathsafe_ellipse-3.0.0")
if str(_ELLIPSE) not in sys.path:
    sys.path.insert(0, str(_ELLIPSE))

from ellipsenet.data.path_sampling import adaptive_indices  # noqa: E402

DEFAULT_NUM_RAYS = 16
DEFAULT_MAX_RANGE_M = 2.0
DEFAULT_POLYGON_SCALE = 0.4


def uniform_indices(pts: np.ndarray, spacing_m: float) -> np.ndarray:
    """Indices of a uniform arclength sampling, endpoints included."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 2:
        return np.arange(len(pts), dtype=np.int64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.arange(0.0, s[-1] + 1e-9, float(spacing_m))
    if targets.size == 0:
        return np.array([0, len(pts) - 1], dtype=np.int64)
    if targets[-1] < s[-1] - 1e-9:
        targets = np.append(targets, s[-1])
    idx = np.clip(np.searchsorted(s, targets), 1, len(s) - 1)
    return np.unique(np.concatenate([[0], idx, [len(s) - 1]])).astype(np.int64)


def uniform_stations(pts: np.ndarray, spacing_m: float) -> np.ndarray:
    """Points at exact arclength multiples of spacing_m, endpoints included."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 2:
        return pts.copy()
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.arange(0.0, s[-1] + 1e-9, float(spacing_m))
    if targets.size == 0:
        targets = np.array([0.0, s[-1]])
    if targets[-1] < s[-1] - 1e-9:
        targets = np.append(targets, s[-1])
    return np.stack([np.interp(targets, s, pts[:, 0]), np.interp(targets, s, pts[:, 1])], axis=1)


def select_stations(
    pts: np.ndarray,
    blocked: np.ndarray,
    resolution_m: float,
    num_rays: int = DEFAULT_NUM_RAYS,
    max_range: Optional[float] = DEFAULT_MAX_RANGE_M,
    polygon_scale: float = DEFAULT_POLYGON_SCALE,
    spacing_gain: Optional[float] = None,
) -> np.ndarray:
    """LiDAR-polygon walk from the package sampler; endpoints are preserved."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 2:
        return np.arange(len(pts), dtype=np.int64)
    result = adaptive_indices(
        pts, np.asarray(blocked), float(resolution_m),
        num_rays=int(num_rays), polygon_scale=float(polygon_scale),
        max_range=None if max_range is None else float(max_range),
        spacing_gain=spacing_gain,
    )
    idx = np.asarray(result.indices, dtype=np.int64)
    return np.unique(np.concatenate([[0], idx, [len(pts) - 1]])).astype(np.int64)


def fixed_count_stations(pts: np.ndarray, count: int) -> np.ndarray:
    """Exactly count points at equal arclength, first and last point included."""
    pts = np.asarray(pts, dtype=np.float64)
    count = int(count)
    if count <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if count == 1:
        return pts[:1].copy()
    if len(pts) == 1:
        return np.repeat(pts[:1], count, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 1e-12:
        return np.repeat(pts[:1], count, axis=0)
    targets = np.linspace(0.0, s[-1], count)
    return np.stack([np.interp(targets, s, pts[:, 0]), np.interp(targets, s, pts[:, 1])], axis=1)