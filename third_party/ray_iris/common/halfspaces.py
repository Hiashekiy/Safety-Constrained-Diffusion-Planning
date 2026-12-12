"""Ellipse to half-spaces, and half-spaces back to a convex polygon.

The half-space form A @ x <= bias is what a planner consumes. For an ellipse
{x : (x - c)^T P (x - c) <= 1} the useful cut through a point q outside it is
tangent-like: the normal is Q (q - c) with Q = P^T P, and the offset is
normal . q minus a safety margin, so q itself stays outside by that margin. This is the
greedy farthest-point peeling that Neural-IRIS used to build its safe regions, kept
identical here because the frozen polygon geometry depends on it.
"""
from __future__ import annotations

import numpy as np


def generate_safe_region(quadratic_form, center_cells, obstacle_points, patch_size=128,
                         safety_margin=0.5):
    """A @ x <= b for the largest convex region inside the patch around the ellipse.

    quadratic_form is P (2, 2), center_cells the ellipse centre, obstacle_points the
    (K, 2) obstacle boundary points in patch cells. The returned A has unit rows and b is
    in cells. Four patch-boundary walls always come first, then one face per obstacle
    point that is still reachable after the faces already added.

    With no obstacle points the region is the whole patch shrunk by safety_margin.
    """
    # The P dtype is kept on purpose: the reference built a float32 P for the free-centre
    # path and a float64 one for the ray-centre path, and the face normals inherit it.
    p_mat = np.asarray(quadratic_form)
    if p_mat.shape != (2, 2):
        raise ValueError("quadratic_form must be (2, 2), got %r" % (p_mat.shape,))
    center = np.asarray(center_cells, dtype=float).reshape(2)

    if obstacle_points is None or len(obstacle_points) == 0:
        a_arr = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=float)
        b_arr = np.array([patch_size - safety_margin, safety_margin,
                          patch_size - safety_margin, safety_margin], dtype=float)
        return a_arr, b_arr

    obs = np.asarray(obstacle_points, dtype=float).reshape(-1, 2)
    max_faces = len(obs)
    a_arr = np.zeros((4 + max_faces, 2))
    b_arr = np.zeros(4 + max_faces)

    a_arr[0:4] = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    b_arr[0:4] = [patch_size - safety_margin, safety_margin,
                  patch_size - safety_margin, safety_margin]
    face_count = 4

    try:
        q_mat = p_mat.T @ p_mat
        diffs = obs - center
        dists = np.sum((diffs @ q_mat) * diffs, axis=1)

        active_obs = obs[np.argsort(dists)]
        while len(active_obs) > 0:
            point = active_obs[0]
            normal = q_mat @ (point - center)
            norm_n = np.linalg.norm(normal)

            if norm_n > 1e-6:
                normal = normal / norm_n
                a_arr[face_count] = normal
                b_val = np.dot(normal, point) - safety_margin
                b_arr[face_count] = b_val
                face_count += 1

                distances = np.dot(active_obs[1:], normal)
                mask = distances <= b_val + 1e-3
                active_obs = active_obs[1:][mask]
            else:
                active_obs = active_obs[1:]

    except np.linalg.LinAlgError:
        pass

    return a_arr[:face_count], b_arr[:face_count]


def constraints_to_vertices(a_mat, b_vec, interior_point):
    """Vertices of the polygon {x : A x <= b}, or None when it is degenerate.

    interior_point must satisfy every constraint strictly; it is the point scipy starts
    from. The vertices come back in convex-hull order, so polygon_area can walk them
    without a further sort. Fewer than three half-spaces or fewer than three vertices
    means there is no polygon, and None is returned.
    """
    if a_mat is None or b_vec is None:
        return None
    a_mat = np.asarray(a_mat, dtype=float).reshape(-1, 2)
    b_vec = np.asarray(b_vec, dtype=float).reshape(-1)
    if a_mat.shape[0] < 3:
        return None

    try:
        from scipy.spatial import ConvexHull, HalfspaceIntersection
    except ImportError as exc:  # pragma: no cover - scipy is a declared dependency
        raise RuntimeError("scipy is required for the polygon conversion") from exc

    try:
        halfspaces = np.hstack([a_mat, -b_vec.reshape(-1, 1)])
        hs = HalfspaceIntersection(halfspaces, np.asarray(interior_point, dtype=float).reshape(2))
        if len(hs.intersections) < 3:
            return None
        hull = ConvexHull(hs.intersections)
        return hs.intersections[hull.vertices]
    except Exception:
        return None


def polygon_area(vertices):
    """Shoelace area of a convex polygon (k, 2); 0.0 when it has fewer than 3 vertices."""
    if vertices is None:
        return 0.0
    points = np.asarray(vertices, dtype=float).reshape(-1, 2)
    if points.shape[0] < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def points_in_halfspaces(points, a_mat, b_vec, tolerance=0.0):
    """(N, 2) -> (N,) bool, True where A x <= b + tolerance holds for every row."""
    pts = np.atleast_2d(np.asarray(points, dtype=float)).reshape(-1, 2)
    a_mat = np.asarray(a_mat, dtype=float).reshape(-1, 2)
    b_vec = np.asarray(b_vec, dtype=float).reshape(-1)
    residuals = pts @ a_mat.T - b_vec
    return np.all(residuals <= float(tolerance), axis=1)

def vertices_from_halfspaces_batch(a_stack, b_stack, counts):
    """Padded half-space stacks -> (vertices, vertex_counts), hull order per sample.

    The same construction as constraints_to_vertices, done for the whole batch: every
    vertex is the intersection of two edge lines, so all pairwise intersections are
    solved at once and filtered by feasibility. Rows at or past counts are ignored, and
    a sample with fewer than three feasible vertices comes back with count 0, matching
    the None that the single-sample helper returns for a degenerate region.
    """
    a_stack = np.asarray(a_stack, dtype=float)
    b_stack = np.asarray(b_stack, dtype=float)
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    if a_stack.ndim != 3 or a_stack.shape[2] != 2:
        raise ValueError("a_stack must be (N, F, 2), got shape %r" % (a_stack.shape,))
    total, width = a_stack.shape[0], a_stack.shape[1]
    if b_stack.shape != (total, width):
        raise ValueError("b_stack must be (N, F) matching a_stack, got shape %r" % (b_stack.shape,))
    if counts.shape[0] != total:
        raise ValueError("counts must have one entry per sample, got %r" % (counts.shape,))
    empty = (np.zeros((total, 0, 2), dtype=float), np.zeros(total, dtype=np.int64))
    if width < 3 or total == 0:
        return empty

    slots = np.arange(width)[None, :]
    in_range = slots < counts[:, None]
    left, right = np.triu_indices(width, 1)
    a1 = a_stack[:, left]
    a2 = a_stack[:, right]
    b1 = b_stack[:, left]
    b2 = b_stack[:, right]
    det = a1[..., 0] * a2[..., 1] - a1[..., 1] * a2[..., 0]
    usable = (np.abs(det) > 1e-12) & in_range[:, left] & in_range[:, right]
    safe_det = np.where(usable, det, 1.0)
    x = (b1 * a2[..., 1] - b2 * a1[..., 1]) / safe_det
    y = (a1[..., 0] * b2 - a2[..., 0] * b1) / safe_det
    candidates = np.stack([x, y], axis=2)

    scale = np.abs(b_stack).max(axis=1) if width else np.zeros(total)
    tolerance = 1e-9 * np.maximum(1.0, scale)
    projected = candidates @ np.swapaxes(a_stack, -1, -2)
    feasible = np.all(projected <= (b_stack + tolerance[:, None])[:, None, :], axis=2)
    keep = usable & feasible
    kept = keep.sum(axis=1)
    width_out = int(kept.max()) if total else 0
    points = np.zeros((total, width_out, 2), dtype=float)
    if width_out:
        rows = np.broadcast_to(np.arange(total)[:, None], keep.shape)
        position = np.cumsum(keep, axis=1) - 1
        points[rows[keep], position[keep]] = candidates[keep]
    short = kept < 3
    if short.any():
        kept = np.where(short, 0, kept)
        points[short] = 0.0
    return _order_rings(points, kept)


def _order_rings(points, counts):
    """Padded vertex sets -> the same sets counter-clockwise around their centroid."""
    points = np.asarray(points, dtype=float)
    counts = np.asarray(counts, dtype=np.int64)
    total, width, _ = points.shape
    if width == 0 or total == 0:
        return points.copy(), counts.copy()
    slots = np.arange(width)[None, :]
    valid = slots < counts[:, None]
    weight = valid.astype(float)
    denom = np.where(counts > 0, counts, 1).astype(float)
    centre = (points * weight[..., None]).sum(axis=1) / denom[:, None]
    angle = np.where(valid, np.arctan2(points[..., 1] - centre[:, None, 1],
                                       points[..., 0] - centre[:, None, 0]), np.inf)
    sample = np.broadcast_to(np.arange(total)[:, None], (total, width))
    order = np.lexsort((np.broadcast_to(slots, (total, width)), angle, sample), axis=1)
    ring = np.take_along_axis(points, order[..., None], axis=1)
    successor = np.take_along_axis(ring, ((slots + 1) % np.where(counts > 0, counts, 1)[:, None])[..., None], axis=1)
    edge = np.sqrt(((successor - ring) ** 2).sum(axis=2))
    keep = valid & (edge > 1e-12)
    kept = keep.sum(axis=1)
    width_out = int(kept.max()) if total else 0
    out = np.zeros((total, width_out, 2), dtype=float)
    if width_out:
        rows = np.broadcast_to(np.arange(total)[:, None], (total, width))
        position = np.cumsum(keep, axis=1) - 1
        out[rows[keep], position[keep]] = ring[keep]
    return out, kept.astype(np.int64)


def polygon_areas_batch(vertices, counts):
    """Shoelace area of every padded polygon; 0.0 where fewer than three vertices."""
    points = np.asarray(vertices, dtype=float)
    counts = np.asarray(counts, dtype=np.int64).reshape(-1)
    total, width, _ = points.shape
    if width == 0 or total == 0:
        return np.zeros(total, dtype=float)
    slots = np.arange(width)[None, :]
    valid = slots < counts[:, None]
    successor = np.take_along_axis(points, ((slots + 1) % np.where(counts > 0, counts, 1)[:, None])[..., None], axis=1)
    cross = points[..., 0] * successor[..., 1] - points[..., 1] * successor[..., 0]
    total_area = np.where(valid, cross, 0.0).sum(axis=1) * 0.5
    return np.where(counts >= 3, np.abs(total_area), 0.0)
