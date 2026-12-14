"""Two-dimensional FIRI: a convex bridge around a seed hull that avoids obstacles.

The loop is GCOPTER's FIRI (third_party/gcopter/gcopter/include/gcopter/firi.hpp)
adapted to 2D and generalised from two seed points to a seed hull:

  * the ellipse is carried as its matrix ``L``, so ``u = L^-1 (x - p)`` is the
    frame where the ellipse is the unit disc;
  * an obstacle point at distance ``d`` in that frame is cut off by the plane
    through the point whose normal points away from the seed hull, so the plane
    contains the whole hull strictly and the three endpoint repair branches of
    the original are unnecessary;
  * constraints are added greedily from the nearest obstacle point outwards,
    skipping the points an earlier plane already excluded;
  * after every pass the maximum-volume inscribed ellipse is recomputed, and the
    loop stops when a pass adds no plane.

The delivered region is the polytope (bounding box intersected with the planes),
not the inscribed ellipse: the polytope contains the seed hull by construction,
which is what makes the corridor pieces of two adjacent local regions non-empty.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from ..geometry.halfspaces import AREA_EPS, GeometryError, area, centroid, ordered_ring
from .config import CorridorConfig, CorridorError, FailureCode
from .geometry2d import (as_halfspaces, chebyshev_inradius, closest_pair, points_inside,
                         polygon_from_halfspaces, polygon_halfspaces, rects_hitting_polygon,
                         separating_plane_through)
from .mvie2d import Ellipse2D, max_volume_inscribed_ellipse

EXCLUDED_TOL = 1e-9
"""A point this close to a retained plane counts as already excluded."""


@dataclass(frozen=True)
class FiriResult:
    """The bridge polytope, its inscribed ellipse and the loop's bookkeeping."""

    A: np.ndarray
    bias: np.ndarray
    vertices: np.ndarray
    ellipse: Optional[Ellipse2D]
    iterations: int
    planes_added: int
    refinements: int
    point_count: int


def firi_2d(seed_vertices: np.ndarray, obstacle_points: np.ndarray,
            box: Tuple[np.ndarray, np.ndarray], config: CorridorConfig,
            rectangles: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
            ) -> FiriResult:
    """Bridge polytope around ``seed_vertices`` inside ``box`` avoiding the points.

    ``rectangles`` is the exact obstacle geometry ``(corners, lo, hi)`` used for the
    final collision check and for the separating-plane refinement; the point cloud
    is only an approximation of it.
    """
    cfg = config.validated()
    hull = ordered_ring(np.asarray(seed_vertices, dtype=np.float64).reshape(-1, 2))
    if len(hull) < 3 or area(hull) <= AREA_EPS:
        raise CorridorError(FailureCode.FIRI_INITIALIZATION_FAILED,
                            "the seed hull is empty or degenerate", area=float(area(hull)))
    try:
        centre_seed = centroid(hull)
    except GeometryError as error:
        raise CorridorError(FailureCode.FIRI_INITIALIZATION_FAILED,
                            f"the seed hull has no centroid: {error}") from error
    spread = float(np.linalg.norm(hull - centre_seed, axis=1).max())
    if spread <= 0.0:
        raise CorridorError(FailureCode.FIRI_INITIALIZATION_FAILED,
                            "the seed hull collapses to a point")

    A_box, bias_box = as_halfspaces(*box)
    if not np.all(points_inside(hull, A_box, bias_box, tol=1e-9)):
        raise CorridorError(FailureCode.FIRI_INITIALIZATION_FAILED,
                            "the bounding box does not contain the seed hull")

    points = np.asarray(obstacle_points, dtype=np.float64).reshape(-1, 2)
    points = points[points_inside(points, A_box, bias_box, tol=1e-9)]
    _reject_points_inside_hull(points, hull)

    rows_A = np.array(A_box, dtype=np.float64, copy=True)
    rows_b = np.array(bias_box, dtype=np.float64, copy=True)
    centre = centre_seed.copy()
    matrix = np.eye(2) * spread
    ellipse: Optional[Ellipse2D] = None
    used = np.zeros(len(points), dtype=bool)
    planes = 0
    iterations = 0

    for iteration in range(1, cfg.firi_max_iterations + 1):
        iterations = iteration
        forward = np.linalg.inv(matrix)
        local = (points - centre) @ forward.T
        distances = np.where(used, np.inf, np.linalg.norm(local, axis=1))
        added = 0
        for index in np.argsort(distances, kind="stable"):
            if not np.isfinite(distances[index]):
                break
            if _excluded(points[index], rows_A, rows_b):
                used[index] = True
                continue
            plane = separating_plane_through(points[index], hull)
            if plane is None:
                raise CorridorError(FailureCode.SEED_HULL_COLLIDES_WITH_OBSTACLE,
                                    "an obstacle point lies on the seed hull",
                                    point=points[index].tolist())
            rows_A = np.vstack([rows_A, plane[0]])
            rows_b = np.concatenate([rows_b, [plane[1]]])
            planes += 1
            added += 1

        ellipse = max_volume_inscribed_ellipse(rows_A, rows_b, cfg)
        if ellipse is None:
            raise CorridorError(FailureCode.FIRI_OPTIMIZATION_FAILED,
                                "no inscribed ellipse exists for the bridge polytope")
        centre, matrix = ellipse.centre, ellipse.matrix
        if added == 0:
            break

    refinements = 0
    while rectangles is not None:
        corners, low, high = rectangles
        vertices = _polytope_vertices(rows_A, rows_b, cfg)
        hits = rects_hitting_polygon(vertices, corners, low, high, tol=-cfg.geometry_eps)
        if hits.size == 0:
            break
        if refinements >= cfg.firi_max_collision_refinements:
            raise CorridorError(FailureCode.FIRI_OUTPUT_COLLISION,
                                "the bridge still overlaps obstacles after the refinement budget",
                                refinements=refinements, overlapping=int(hits.size))
        for index in hits:
            hit_point, _, distance = closest_pair(corners[index], hull)
            if distance <= 0.0:
                raise CorridorError(FailureCode.SEED_HULL_COLLIDES_WITH_OBSTACLE,
                                    "the seed hull touches an obstacle")
            plane = separating_plane_through(hit_point, hull)
            if plane is None:
                raise CorridorError(FailureCode.SEED_HULL_COLLIDES_WITH_OBSTACLE,
                                    "the seed hull touches an obstacle")
            duplicate = np.any((np.abs(rows_A - plane[0]) < cfg.geometry_eps).all(axis=1)
                               & (np.abs(rows_b - plane[1]) < cfg.geometry_eps))
            if duplicate:
                continue
            rows_A = np.vstack([rows_A, plane[0]])
            rows_b = np.concatenate([rows_b, [plane[1]]])
        refinements += 1
        ellipse = max_volume_inscribed_ellipse(rows_A, rows_b, cfg)
        if ellipse is None:
            raise CorridorError(FailureCode.FIRI_OPTIMIZATION_FAILED,
                                "no inscribed ellipse exists after an obstacle refinement")
        centre, matrix = ellipse.centre, ellipse.matrix

    vertices = _polytope_vertices(rows_A, rows_b, cfg)
    if not np.all(points_inside(hull, rows_A, rows_b, tol=1e-9)):
        raise CorridorError(FailureCode.FIRI_SEED_NOT_CONTAINED,
                            "the bridge polytope does not contain the seed hull")
    if chebyshev_inradius(rows_A, rows_b) < cfg.minimum_corridor_inradius:
        raise CorridorError(FailureCode.FIRI_OUTPUT_DEGENERATE,
                            "the bridge has no usable inradius",
                            inradius=chebyshev_inradius(rows_A, rows_b))
    return FiriResult(A=rows_A, bias=rows_b, vertices=vertices, ellipse=ellipse,
                      iterations=iterations, planes_added=planes,
                      refinements=refinements, point_count=int(len(points)))


def _excluded(point: np.ndarray, A: np.ndarray, bias: np.ndarray) -> bool:
    """True when the point already violates one of the retained halfspaces."""
    return bool(np.any(A @ point + (-bias) > -EXCLUDED_TOL))


def _reject_points_inside_hull(points: np.ndarray, hull: np.ndarray) -> None:
    """A point cloud touching the seed hull means the seeds themselves collide."""
    if len(points) == 0:
        return
    A, bias = polygon_halfspaces(hull)
    inside = points_inside(points, A, bias, tol=0.0)
    if bool(inside.any()):
        raise CorridorError(FailureCode.SEED_HULL_COLLIDES_WITH_OBSTACLE,
                            "an obstacle point lies inside the seed hull",
                            points=points[inside].tolist())


def _polytope_vertices(A: np.ndarray, bias: np.ndarray, config: CorridorConfig) -> np.ndarray:
    """Vertices of the bounded polytope, or a failure when it is unbounded."""
    vertices = polygon_from_halfspaces(A, bias, min_area=AREA_EPS)
    if vertices is None:
        raise CorridorError(FailureCode.FIRI_OUTPUT_UNBOUNDED,
                            "the bridge polytope is empty, unbounded or degenerate")
    return vertices
