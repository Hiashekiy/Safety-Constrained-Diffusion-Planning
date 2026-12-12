"""Halfspace and polygon helpers.

A convex region is carried as `A x <= bias` with unit row normals, so
`bias - A @ centre` is a metre distance.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

AREA_EPS = 1e-6


class GeometryError(RuntimeError):
    """Raised when a region is empty, degenerate or self-inconsistent."""


def normalise_halfspaces(A: np.ndarray, bias: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Scale every row to a unit normal; drop rows with a vanishing normal."""
    A = np.asarray(A, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    norms = np.linalg.norm(A, axis=1)
    keep = norms > 1e-12
    if not np.any(keep):
        raise GeometryError("all halfspace normals are zero")
    return A[keep] / norms[keep, None], bias[keep] / norms[keep]


def ordered_ring(vertices: np.ndarray) -> np.ndarray:
    """A convex polygon's vertices in counter-clockwise boundary order.

    Sorting by angle around the centroid is exact for the convex inputs this
    module sees (obstacle-free regions and their intersections), and it avoids a
    qhull round trip that costs about a millisecond per polygon.
    """
    points = np.asarray(vertices, dtype=np.float64)
    centre = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0])
    points = points[np.argsort(angle, kind="stable")]
    # Drop repeated points in one vectorised pass; a per-point loop of
    # np.linalg.norm was a third of the assembly cost at 158 regions.
    closed = np.vstack([points, points[:1]])
    edges = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    keep = edges > 1e-12
    if not keep.any():
        return points[:0]
    return points[keep]


def halfspaces_from_vertices(vertices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Outward unit normals and offsets of a convex polygon's edges."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if len(vertices) < 3:
        raise GeometryError(f"need at least 3 vertices, got {len(vertices)}")
    ring = ordered_ring(vertices)
    if len(ring) < 3:
        raise GeometryError("the vertex set collapses to a point or a segment")
    edges = np.roll(ring, -1, axis=0) - ring
    lengths = np.linalg.norm(edges, axis=1)
    keep = lengths > 1e-12
    if keep.sum() < 3:
        raise GeometryError("the vertex set has fewer than 3 distinct edges")
    # Counter-clockwise traversal keeps the interior on the left, so the outward
    # normal of the edge (dx, dy) is (dy, -dx) / |edge|.
    normals = np.stack([edges[keep, 1], -edges[keep, 0]], axis=1) / lengths[keep, None]
    offsets = np.einsum("ij,ij->i", normals, ring[keep])
    return normalise_halfspaces(normals, offsets)


def axes_from_matrices(p_mats: np.ndarray, scale: float):
    """Batched eigendecomposition of the ellipse quadratic forms.

    -> (a (N,), b (N,), theta (N,)) with the same convention as
    NeuralIRISAdapter._axes_from_matrix: descending eigenvalue is the major axis, the
    semi-axes are scale / eigenvalue, and theta points along the major axis.
    """
    p = np.asarray(p_mats, dtype=np.float64)
    n = p.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    try:
        evals, evecs = np.linalg.eigh(p)
    except np.linalg.LinAlgError:
        return np.zeros(n), np.zeros(n), np.zeros(n)
    order = np.argsort(evals, axis=1)[:, ::-1]
    evals = np.clip(np.take_along_axis(evals, order, axis=1), 1e-12, None)
    rows = np.arange(n)
    major = evecs[rows, :, order[:, 0]]
    a_axis = float(scale) / evals[:, 0]
    b_axis = float(scale) / evals[:, 1]
    theta = np.arctan2(major[:, 1], major[:, 0])
    return a_axis, b_axis, theta


def vertices_from_halfspaces(A: np.ndarray, bias: np.ndarray, interior: np.ndarray) -> np.ndarray:
    """Vertices of the bounded polygon described by the halfspaces."""
    A, bias = normalise_halfspaces(A, bias)
    if len(A) < 3:
        raise GeometryError("a bounded 2D polygon needs at least 3 halfspaces")
    halfspaces = np.hstack([A, -bias.reshape(-1, 1)])
    try:
        hs = HalfspaceIntersection(halfspaces, np.asarray(interior, dtype=np.float64))
        hull = ConvexHull(hs.intersections)
    except Exception as exc:  # QhullError when empty or degenerate
        raise GeometryError(f"polygon is empty or degenerate: {exc}") from exc
    return np.asarray(hs.intersections[hull.vertices], dtype=np.float64)


def area(vertices: np.ndarray) -> float:
    points = np.asarray(vertices, dtype=np.float64)
    if len(points) < 3:
        return 0.0
    x, y = points[:, 0], points[:, 1]
    x_next = np.concatenate([x[1:], x[:1]])
    y_next = np.concatenate([y[1:], y[:1]])
    return 0.5 * abs(float(np.dot(x, y_next) - np.dot(y, x_next)))


def centroid(vertices: np.ndarray) -> np.ndarray:
    """Area centroid (shoelace), which lies inside a non-degenerate convex polygon."""
    points = np.asarray(vertices, dtype=np.float64)
    if len(points) < 3:
        raise GeometryError("need at least 3 vertices for a centroid")
    x, y = points[:, 0], points[:, 1]
    x_next = np.concatenate([x[1:], x[:1]])
    y_next = np.concatenate([y[1:], y[:1]])
    cross = x * y_next - x_next * y
    signed = 0.5 * float(cross.sum())
    if abs(signed) < AREA_EPS:
        raise GeometryError(f"degenerate polygon, signed area {signed:.3e}")
    return np.array([
        float(((x + x_next) * cross).sum() / (6.0 * signed)),
        float(((y + y_next) * cross).sum() / (6.0 * signed)),
    ])


def to_unit_box(A: np.ndarray, bias: np.ndarray, centre: np.ndarray,
                 map_size_m: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rewrite halfspaces and centres from metres into the [-1, 1] unit box.

    With `x_m = s (x_n + 1)` and `s = map_size / 2` the inequality
    `a . x_m <= b` becomes `a . x_n <= (b - s (a_x + a_y)) / s`, and because the
    scaling is uniform the normal stays unit and `g` is unchanged.
    """
    A = np.asarray(A, dtype=np.float64)
    s = 0.5 * float(map_size_m)
    bias_n = (np.asarray(bias, dtype=np.float64) - s * (A[..., 0] + A[..., 1])) / s
    centre_n = (np.asarray(centre, dtype=np.float64) - s) / s
    return A, bias_n, centre_n


def vertices_of_halfspaces(A: np.ndarray, bias: np.ndarray,
                           tol_scale: float = 1e-9) -> Optional[np.ndarray]:
    """Vertices of {x : A x <= bias} from the pairwise line intersections.

    Exact for a convex polygon defined by a handful of halfspaces, where the
    qhull route costs about a millisecond per call in fixed overhead. All
    pairwise intersections are solved at once and filtered by feasibility;
    the survivors are the polygon's vertices, which `ordered_ring` orders.
    """
    A = np.asarray(A, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    if len(A) < 3:
        return None
    left, right = np.triu_indices(len(A), 1)
    a1, a2 = A[left], A[right]
    determinant = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
    usable = np.abs(determinant) > 1e-12
    if not usable.any():
        return None
    a1, a2, det = a1[usable], a2[usable], determinant[usable]
    b1, b2 = bias[left][usable], bias[right][usable]
    candidates = np.stack([(b1 * a2[:, 1] - b2 * a1[:, 1]) / det,
                           (a1[:, 0] * b2 - a2[:, 0] * b1) / det], axis=1)
    tolerance = tol_scale * max(1.0, float(np.max(np.abs(bias))))
    feasible = np.all(candidates @ A.T <= bias + tolerance, axis=1)
    points = candidates[feasible]
    if len(points) < 3:
        return None
    return ordered_ring(points)


def intersect_halfspaces(left: Tuple[np.ndarray, np.ndarray],
                         right: Tuple[np.ndarray, np.ndarray]) -> Optional[np.ndarray]:
    """Vertices of the overlap of two convex regions given as (A, bias).

    The overlap of two convex polygons is the intersection of their
    halfspaces, so no shapely round trip is needed: measured 79 overlaps at
    14 ms with shapely and 2 ms this way.
    """
    A = np.vstack([np.asarray(left[0], dtype=np.float64),
                   np.asarray(right[0], dtype=np.float64)])
    bias = np.concatenate([np.asarray(left[1], dtype=np.float64).reshape(-1),
                           np.asarray(right[1], dtype=np.float64).reshape(-1)])
    return vertices_of_halfspaces(A, bias)


def intersect_polygons(left_vertices: np.ndarray, right_vertices: np.ndarray) -> Optional[np.ndarray]:
    """Vertices of the intersection polygon, or None when it is empty or degenerate."""
    from shapely.geometry import Polygon

    left = Polygon(np.asarray(left_vertices, dtype=np.float64)).buffer(0)
    right = Polygon(np.asarray(right_vertices, dtype=np.float64)).buffer(0)
    if left.is_empty or right.is_empty:
        return None
    common = left.intersection(right)
    if common.is_empty or common.geom_type != "Polygon" or common.area <= AREA_EPS:
        return None
    return np.asarray(common.exterior.coords, dtype=np.float64)[:-1]


def convex_hull(vertices: List[np.ndarray]) -> np.ndarray:
    points = np.vstack([np.asarray(v, dtype=np.float64) for v in vertices])
    hull = ConvexHull(points)
    return points[hull.vertices]
