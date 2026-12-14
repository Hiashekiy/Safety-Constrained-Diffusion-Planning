"""Planar convex geometry for the 2D FIRI corridor.

Halfspaces follow the repository convention: the rows of ``A`` are unit outward
normals and ``a . x <= bias`` keeps the region. Polygons are ``(k, 2)`` vertex
arrays in counter-clockwise order, produced by the existing
``safety_diffusion.geometry.halfspaces`` helpers so the corridor shares the
conventions of the region pipeline.

Intersection solves all pairwise line intersections at once and filters them by
feasibility, the Chebyshev centre is a two-variable LP, and collision tests use
the separating-axis theorem against axis-aligned obstacle rectangles.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from ..geometry.halfspaces import (AREA_EPS, GeometryError, area, centroid,
                                   halfspaces_from_vertices, normalise_halfspaces,
                                   ordered_ring, vertices_of_halfspaces)


def as_halfspaces(A: np.ndarray, bias: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unit-norm rows; raises GeometryError when every normal vanishes."""
    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    if len(A) != len(bias):
        raise GeometryError(f"{len(A)} normals against {len(bias)} offsets")
    return normalise_halfspaces(A, bias)


def polygon_from_halfspaces(A: np.ndarray, bias: np.ndarray,
                            min_area: float = AREA_EPS) -> Optional[np.ndarray]:
    """Vertices of a bounded, non-degenerate polygon, or None."""
    try:
        A, bias = as_halfspaces(A, bias)
    except GeometryError:
        return None
    if len(A) < 3:
        return None
    vertices = vertices_of_halfspaces(A, bias)
    if vertices is None or len(vertices) < 3 or area(vertices) <= min_area:
        return None
    return vertices


def chebyshev_ball(A: np.ndarray, bias: np.ndarray
                   ) -> Optional[Tuple[np.ndarray, float]]:
    """Centre and radius of the largest inscribed disc, or None when empty.

    With unit normals the constraint set is ``A c + r <= bias`` in the three
    variables ``(c_x, c_y, r)``; maximising ``r`` means minimising ``-r``.
    """
    try:
        A, bias = as_halfspaces(A, bias)
    except GeometryError:
        return None
    if len(A) < 2:
        return None
    objective = np.array([0.0, 0.0, -1.0])
    constraints = np.hstack([A, np.ones((len(A), 1))])
    result = linprog(objective, A_ub=constraints, b_ub=bias,
                     bounds=[(None, None), (None, None), (0.0, None)], method="highs")
    if not result.success or result.x is None:
        return None
    centre = np.asarray(result.x[:2], dtype=np.float64)
    radius = float(result.x[2])
    if not np.isfinite(radius) or radius <= 0.0:
        return None
    return centre, radius


def chebyshev_inradius(A: np.ndarray, bias: np.ndarray) -> float:
    """Inradius of the region, or 0 when it is empty or has no interior."""
    ball = chebyshev_ball(A, bias)
    return 0.0 if ball is None else float(ball[1])


def polygon_halfspaces(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Outward halfspaces of a convex polygon's edges."""
    return halfspaces_from_vertices(vertices)


def polygon_inradius(vertices: np.ndarray) -> float:
    """Inradius of a convex polygon given by its vertices."""
    try:
        A, bias = halfspaces_from_vertices(vertices)
    except GeometryError:
        return 0.0
    return chebyshev_inradius(A, bias)


def points_inside(points: np.ndarray, A: np.ndarray, bias: np.ndarray,
                  tol: float = 1e-9) -> np.ndarray:
    """Boolean mask of the points satisfying every halfspace within ``tol``."""
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    return np.all(pts @ A.T <= bias + tol, axis=1)


def edge_normals(vertices: np.ndarray) -> np.ndarray:
    """Outward unit normals of a counter-clockwise convex polygon's edges."""
    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    if len(points) < 3:
        return np.zeros((0, 2))
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 1e-12
    if not keep.any():
        return np.zeros((0, 2))
    return np.stack([edges[keep, 1], -edges[keep, 0]], axis=1) / lengths[keep, None]


def project_onto_polygon(point: np.ndarray, vertices: np.ndarray
                         ) -> Tuple[np.ndarray, float]:
    """Euclidean projection of a point onto a convex polygon and its distance."""
    p = np.asarray(point, dtype=np.float64).reshape(2)
    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    try:
        A, bias = halfspaces_from_vertices(points)
    except GeometryError:
        return p.copy(), 0.0
    if bool(points_inside(p, A, bias, tol=0.0)[0]):
        return p.copy(), 0.0
    following = np.roll(points, -1, axis=0)
    segments = following - points
    lengths2 = np.einsum("ij,ij->i", segments, segments)
    safe = np.where(lengths2 > 1e-18, lengths2, 1.0)
    t = np.clip(np.einsum("ij,ij->i", p - points, segments) / safe, 0.0, 1.0)
    closest = points + t[:, None] * segments
    distances = np.linalg.norm(p - closest, axis=1)
    index = int(np.argmin(distances))
    return closest[index], float(distances[index])


def separating_plane_through(point: np.ndarray, hull_vertices: np.ndarray
                             ) -> Optional[Tuple[np.ndarray, float]]:
    """Halfspace ``n . x <= n . point`` that holds the whole hull and not the point.

    The normal points from the projection of ``point`` onto the hull towards the
    point, so every hull vertex satisfies ``n . x <= n . q* < n . point``: the
    plane passes through the obstacle point and strictly separates it from the
    seed hull. This is the multi-point replacement for GCOPTER's two-endpoint
    repair construction.
    """
    p = np.asarray(point, dtype=np.float64).reshape(2)
    projection, distance = project_onto_polygon(p, hull_vertices)
    if distance <= 1e-12:
        return None
    normal = (p - projection) / distance
    return normal, float(normal @ p)


def convex_polygons_intersect(first: np.ndarray, second: np.ndarray,
                              tol: float = 0.0) -> bool:
    """Separating-axis test: True when the two convex polygons overlap."""
    a = np.asarray(first, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(second, dtype=np.float64).reshape(-1, 2)
    if len(a) < 3 or len(b) < 3:
        return False
    axes = np.vstack([edge_normals(a), edge_normals(b)])
    if len(axes) == 0:
        return False
    a_proj = a @ axes.T
    b_proj = b @ axes.T
    separated = ((a_proj.max(axis=0) < b_proj.min(axis=0) - tol)
                 | (b_proj.max(axis=0) < a_proj.min(axis=0) - tol))
    return not bool(separated.any())


def hull_of_points(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull of a point set."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 3:
        raise GeometryError("a hull needs at least 3 points")
    hull = ConvexHull(pts)
    return ordered_ring(pts[hull.vertices])


def rect_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Counter-clockwise corners of one axis-aligned rectangle."""
    lo = np.asarray(lo, dtype=np.float64).reshape(2)
    hi = np.asarray(hi, dtype=np.float64).reshape(2)
    return np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])


def rects_from_mask(blocked: np.ndarray, resolution_m: float,
                    window: Optional[Sequence[int]] = None,
                    inflation: float = 0.0
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Occupied cells inside ``window`` as inflated rectangles.

    ``window`` is ``(row0, row1, col0, col1)`` with exclusive upper bounds, so a
    local region of interest never copies the whole map. Returns the corners
    ``(m, 4, 2)``, the lower ``(m, 2)`` and the upper ``(m, 2)`` corners.
    """
    mask = np.asarray(blocked).astype(bool)
    rows, cols = mask.shape
    if window is None:
        r0, r1, c0, c1 = 0, rows, 0, cols
    else:
        r0, r1, c0, c1 = (int(value) for value in window)
        r0, r1 = max(r0, 0), min(r1, rows)
        c0, c1 = max(c0, 0), min(c1, cols)
    empty = (np.zeros((0, 4, 2)), np.zeros((0, 2)), np.zeros((0, 2)))
    if r1 <= r0 or c1 <= c0:
        return empty
    sub = mask[r0:r1, c0:c1]
    rows_idx, cols_idx = np.nonzero(sub)
    if len(rows_idx) == 0:
        return empty
    rows_idx = rows_idx + r0
    cols_idx = cols_idx + c0
    lo = np.stack([cols_idx * resolution_m - inflation,
                   rows_idx * resolution_m - inflation], axis=1)
    hi = np.stack([(cols_idx + 1) * resolution_m + inflation,
                   (rows_idx + 1) * resolution_m + inflation], axis=1)
    corners = np.stack([lo,
                        np.stack([hi[:, 0], lo[:, 1]], axis=1),
                        hi,
                        np.stack([lo[:, 0], hi[:, 1]], axis=1)], axis=1)
    return corners, lo, hi


def rects_hitting_polygon(polygon: np.ndarray, corners: np.ndarray,
                          lo: np.ndarray, hi: np.ndarray,
                          tol: float = 0.0) -> np.ndarray:
    """Indices of the rectangles that overlap the convex polygon.

    Bounding boxes reject most rectangles, then the separating-axis test runs on
    the survivors in one vectorised pass over the polygon's edge normals plus the
    two axis directions.
    """
    poly = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    if len(poly) < 3 or len(corners) == 0:
        return np.zeros(0, dtype=np.int64)
    low = poly.min(axis=0)
    high = poly.max(axis=0)
    candidates = np.flatnonzero((lo[:, 0] <= high[0] + tol) & (hi[:, 0] >= low[0] - tol)
                                & (lo[:, 1] <= high[1] + tol) & (hi[:, 1] >= low[1] - tol))
    if candidates.size == 0:
        return candidates
    axes = np.vstack([edge_normals(poly), np.array([[1.0, 0.0], [0.0, 1.0]])])
    poly_proj = poly @ axes.T
    poly_min = poly_proj.min(axis=0)
    poly_max = poly_proj.max(axis=0)
    rect_proj = np.asarray(corners, dtype=np.float64)[candidates] @ axes.T
    rect_min = rect_proj.min(axis=1)
    rect_max = rect_proj.max(axis=1)
    separated = ((poly_max[None, :] < rect_min - tol)
                 | (rect_max < poly_min[None, :] - tol))
    return candidates[~separated.any(axis=1)]


def closest_pair(first: np.ndarray, second: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray, float]:
    """Closest pair of points between two convex polygons.

    Vertices of each polygon are projected onto the other, which is exact: the
    minimum distance between two disjoint convex polygons is attained at a vertex
    of one of them.
    """
    a = np.asarray(first, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(second, dtype=np.float64).reshape(-1, 2)
    best = (None, None, np.inf)
    for point in a:
        projection, distance = project_onto_polygon(point, b)
        if distance < best[2]:
            best = (point, projection, distance)
    for point in b:
        projection, distance = project_onto_polygon(point, a)
        if distance < best[2]:
            best = (projection, point, distance)
    if best[0] is None:
        return a[0], b[0], 0.0
    return np.asarray(best[0], dtype=np.float64), np.asarray(best[1], dtype=np.float64), float(best[2])


def segment_hits_polygon(start: np.ndarray, end: np.ndarray, vertices: np.ndarray,
                         tol: float = 0.0) -> bool:
    """True when the segment crosses or touches the convex polygon.

    An endpoint inside the polygon hits, and so does a proper crossing with any
    edge. The corridor uses this only for diagnostics: the anchor-to-anchor segment
    is the straight line whose hull must stay obstacle free, so a crossing explains
    a refused bridge.
    """
    p = np.asarray(start, dtype=np.float64).reshape(2)
    q = np.asarray(end, dtype=np.float64).reshape(2)
    points = np.asarray(vertices, dtype=np.float64).reshape(-1, 2)
    try:
        A, bias = halfspaces_from_vertices(points)
    except GeometryError:
        return False
    if bool(points_inside(np.stack([p, q]), A, bias, tol=tol).any()):
        return True
    following = np.roll(points, -1, axis=0)
    direction = q - p
    edge = following - points
    denominator = direction[0] * edge[:, 1] - direction[1] * edge[:, 0]
    keep = np.abs(denominator) > 1e-15
    if not keep.any():
        return False
    offset = points[keep] - p
    t = (offset[:, 0] * edge[keep, 1] - offset[:, 1] * edge[keep, 0]) / denominator[keep]
    u = (offset[:, 0] * direction[1] - offset[:, 1] * direction[0]) / denominator[keep]
    return bool(np.any((t >= -tol) & (t <= 1.0 + tol) & (u >= -tol) & (u <= 1.0 + tol)))


def bbox_of_points(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Lower and upper corners of a point set's bounding box."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return pts.min(axis=0), pts.max(axis=0)
