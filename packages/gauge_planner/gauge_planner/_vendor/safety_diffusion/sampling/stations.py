"""Station selection along a trajectory.

Pure numpy. The PathSafe-Ellipse LiDAR walk (`select_stations`) was removed
together with its external package: nothing in the pipeline used it, and the
package is not part of DiPPeR.
"""

from __future__ import annotations

import numpy as np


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
