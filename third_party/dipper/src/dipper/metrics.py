"""Quantitative checks on a sampled path, so a plan can be accepted or rejected."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocess import MapSpec

OCCUPIED_COST = 50.0


@dataclass(frozen=True)
class PathMetrics:
    path_length_m: float
    start_error_m: float
    goal_error_m: float
    collision_fraction: float
    min_clearance_m: float
    max_cost_along_path: float
    mean_abs_curvature: float
    samples: int

    def as_dict(self) -> dict:
        return {
            "path_length_m": round(self.path_length_m, 4),
            "start_error_m": round(self.start_error_m, 4),
            "goal_error_m": round(self.goal_error_m, 4),
            "collision_fraction": round(self.collision_fraction, 4),
            "min_clearance_m": round(self.min_clearance_m, 4),
            "max_cost_along_path": round(self.max_cost_along_path, 2),
            "mean_abs_curvature": round(self.mean_abs_curvature, 5),
            "samples": self.samples,
        }


def resample_path(path: np.ndarray, step: float) -> np.ndarray:
    """Points every `step` metres along a polyline, endpoints included."""
    path = np.asarray(path, dtype=np.float64)
    if len(path) < 2:
        return path.copy()
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg)])
    total = cumulative[-1]
    if total <= 0:
        return path[:1].copy()
    targets = np.append(np.arange(0.0, total, step), total)
    return np.stack(
        [np.interp(targets, cumulative, path[:, k]) for k in range(path.shape[1])], axis=1
    )


def clearance_field(cost_map: np.ndarray, spec: MapSpec, occupied_cost: float = OCCUPIED_COST) -> np.ndarray:
    """Distance in metres from each free cell to the nearest blocked cell."""
    free = np.asarray(cost_map) < occupied_cost
    if not free.any():
        return np.zeros(free.shape, dtype=np.float32)
    if free.all():
        return np.full(free.shape, np.inf, dtype=np.float32)
    from scipy.ndimage import distance_transform_edt

    return (distance_transform_edt(free) * spec.resolution).astype(np.float32)


def sample_pixels(points_world: np.ndarray, spec: MapSpec):
    points_world = np.asarray(points_world, dtype=np.float64)
    rows = ((points_world[:, 1] - spec.origin[1]) / spec.resolution).round().astype(int)
    cols = ((points_world[:, 0] - spec.origin[0]) / spec.resolution).round().astype(int)
    return np.clip(rows, 0, spec.size - 1), np.clip(cols, 0, spec.size - 1)


def evaluate_path(
    path_world: np.ndarray,
    cost_map: np.ndarray,
    spec: MapSpec = MapSpec(),
    occupied_cost: float = OCCUPIED_COST,
    sample_step: float | None = None,
) -> PathMetrics:
    """Collision, clearance and smoothness of a path against a 0..100 cost grid."""
    path = np.asarray(path_world, dtype=np.float64)
    step = spec.resolution / 2.0 if sample_step is None else sample_step
    points = resample_path(path, step)
    rows, cols = sample_pixels(points, spec)

    costs = np.asarray(cost_map)[rows, cols]
    clearance = clearance_field(cost_map, spec, occupied_cost)[rows, cols]

    seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = float(seg.sum())
    curvature = 0.0
    if len(path) > 2:
        second = path[2:] - 2.0 * path[1:-1] + path[:-2]
        curvature = float(np.abs(second).sum(axis=1).mean())

    return PathMetrics(
        path_length_m=length,
        start_error_m=float(np.linalg.norm(path[0] - points[0])),
        goal_error_m=float(np.linalg.norm(path[-1] - points[-1])),
        collision_fraction=float((costs >= occupied_cost).mean()),
        min_clearance_m=float(np.min(clearance)),
        max_cost_along_path=float(np.max(costs)),
        mean_abs_curvature=curvature,
        samples=int(len(points)),
    )
