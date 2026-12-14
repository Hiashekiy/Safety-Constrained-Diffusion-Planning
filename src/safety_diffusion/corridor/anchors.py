"""Anchor polygons and the seed hull of one corridor pair.

Each local region contributes a small regular polygon around its station whose
radius is a fraction of the station's boundary clearance, so the anchor provably
lies inside its own region. The seed hull is the convex hull of the two anchor
polygons and the two stations.

Keeping the hull this small is deliberate. The hull only has to make each station
interior to the bridge: a station interior to the hull stays interior to the
bridge polytope, and since it is also interior to its own local region, the
intersection of bridge and local region has positive area around it. Taking the
whole local regions instead would drag the hull across obstacle corners that no
separating plane can cut off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np

from .config import CorridorConfig, CorridorError, FailureCode
from .geometry2d import hull_of_points, points_inside


@dataclass(frozen=True)
class AnchorSeed:
    """The seed hull handed to FIRI plus the two anchor polygons that shaped it."""

    hull: np.ndarray
    polygons: Tuple[np.ndarray, np.ndarray]
    radius: float


def anchor_vertices(region: Any, config: CorridorConfig,
                    scale: float = 1.0) -> np.ndarray:
    """Regular polygon around the station, inside the region by construction.

    With clearance ``d = min_j (b_j - a_j . station)`` a disc of radius
    ``rho = min(anchor_radius_max, anchor_radius_ratio * d)`` fits inside the
    region, so every vertex of the regular polygon of that radius does too.
    """
    cfg = config.validated()
    station = np.asarray(region.station, dtype=np.float64).reshape(2)
    A = np.asarray(region.A, dtype=np.float64).reshape(-1, 2)
    bias = np.asarray(region.bias, dtype=np.float64).reshape(-1)
    clearance = float(np.min(bias - A @ station))
    if clearance <= cfg.geometry_eps:
        raise CorridorError(FailureCode.INVALID_SEED_POINT,
                            "the station is not strictly inside its local region",
                            margin=clearance)
    radius = min(cfg.anchor_radius_max, cfg.anchor_radius_ratio * clearance) * float(scale)
    if np.pi * radius * radius < cfg.minimum_anchor_area:
        raise CorridorError(FailureCode.ANCHOR_CONSTRUCTION_FAILED,
                            "the anchor polygon is below the minimum area",
                            radius=radius, area=float(np.pi * radius * radius))
    angles = 2.0 * np.pi * np.arange(cfg.anchor_polygon_vertices) / cfg.anchor_polygon_vertices
    vertices = station + radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    if not bool(points_inside(vertices, A, bias, tol=1e-9).all()):
        raise CorridorError(FailureCode.ANCHOR_CONSTRUCTION_FAILED,
                            "the anchor polygon leaves its local region", radius=radius)
    return vertices


def build_anchor_seed(first: Any, second: Any, config: CorridorConfig,
                      scale: float = 1.0) -> AnchorSeed:
    """Seed hull of one pair: both anchor polygons and both stations."""
    cfg = config.validated()
    first_anchor = anchor_vertices(first, cfg, scale)
    second_anchor = anchor_vertices(second, cfg, scale)
    points = np.vstack([first_anchor, second_anchor,
                        np.asarray(first.station, dtype=np.float64).reshape(1, 2),
                        np.asarray(second.station, dtype=np.float64).reshape(1, 2)])
    try:
        hull = hull_of_points(points)
    except Exception as error:
        raise CorridorError(FailureCode.ANCHOR_CONSTRUCTION_FAILED,
                            f"the seed hull is degenerate: {error}") from error
    radius = float(min(np.linalg.norm(first_anchor - first.station, axis=1).max(),
                       np.linalg.norm(second_anchor - second.station, axis=1).max()))
    return AnchorSeed(hull=hull, polygons=(first_anchor, second_anchor), radius=radius)
