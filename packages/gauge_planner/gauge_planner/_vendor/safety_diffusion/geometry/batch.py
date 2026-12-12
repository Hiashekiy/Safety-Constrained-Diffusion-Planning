"""Batched counterparts of the per-region geometry helpers.

Every function here takes a padded stack plus a per-sample count, so one call
replaces a Python loop over `ORIGINAL_REGION_COUNT` (or twice that) regions. The
scalar helpers in `halfspaces.py` stay the reference implementation: the padded
variants reproduce their arithmetic element by element, including the padded
entries held at a zero contribution, so the results stay bit-identical.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .halfspaces import AREA_EPS, GeometryError, normalise_halfspaces

_EPS = 1e-12


def _row_sums(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Sum each row's leading `counts[i]` entries with a 1-D sum.

    A 1-D `np.sum` and an axis reduction of the same numbers group the additions
    differently, so the padded stack is summed row by row to stay bit-identical to the
    scalar helpers. The loop is over rows, not over geometry: each pass is one sum.
    """
    out = np.zeros(values.shape[0], dtype=np.float64)
    for i, count in enumerate(counts):
        if count:
            out[i] = float(np.sum(values[i, :int(count)]))
    return out


def pad_halfspaces(halfspaces) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """List of (A (F,2), bias (F,)) -> (A (N,F,2), bias (N,F), counts (N,)).

    Padding rows carry a zero normal and a zero offset. A zero normal is linearly
    dependent with every other row, so it never yields a pairwise intersection, and
    `0 <= 0 + tol` keeps it feasible: padded rows can neither create nor cut a
    vertex.
    """
    counts = np.array([len(np.asarray(a)) for a, _ in halfspaces], dtype=np.int64)
    width = int(counts.max()) if counts.size else 0
    A = np.zeros((len(halfspaces), width, 2), dtype=np.float64)
    bias = np.zeros((len(halfspaces), width), dtype=np.float64)
    for i, (a, b) in enumerate(halfspaces):
        a = np.asarray(a, dtype=np.float64)
        A[i, :a.shape[0]] = a
        bias[i, :a.shape[0]] = np.asarray(b, dtype=np.float64).reshape(-1)
    return A, bias, counts


def pad_points(points) -> Tuple[np.ndarray, np.ndarray]:
    """List of (k,2) vertex arrays -> (points (N,K,2), counts (N,))."""
    counts = np.array([len(np.asarray(p)) for p in points], dtype=np.int64)
    width = int(counts.max()) if counts.size else 0
    out = np.zeros((len(points), width, 2), dtype=np.float64)
    for i, p in enumerate(points):
        p = np.asarray(p, dtype=np.float64)
        out[i, :p.shape[0]] = p
    return out, counts


def ordered_rings(points: np.ndarray, counts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Padded vertex sets -> the same sets in counter-clockwise order, de-duplicated.

    The scalar ordered_ring sorts one polygon by angle around its centroid with a
    stable sort and then drops a vertex whose successor coincides with it. Both steps
    are done here for the whole stack with a segmented sort and a segmented edge mask.
    """
    points = np.asarray(points, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    n, width, _ = points.shape
    if width == 0:
        return points.copy(), counts.copy()
    slots = np.arange(width)[None, :]
    valid = slots < counts[:, None]
    weight = valid.astype(np.float64)
    total = weight.sum(axis=1)
    safe_total = np.where(total > 0.0, total, 1.0)
    centre = (points * weight[..., None]).sum(axis=1) / safe_total[:, None]
    dx = points[..., 0] - centre[:, None, 0]
    dy = points[..., 1] - centre[:, None, 1]
    angle = np.where(valid, np.arctan2(dy, dx), np.inf)
    sample = np.broadcast_to(np.arange(n)[:, None], (n, width))
    order = np.lexsort((np.broadcast_to(slots, (n, width)), angle, sample), axis=1)
    ring = np.take_along_axis(points, order[..., None], axis=1)

    nxt = (slots + 1) % np.where(counts > 0, counts, 1)[:, None]
    successor = np.take_along_axis(ring, nxt[..., None], axis=1)
    edge = np.sqrt(((successor - ring) ** 2).sum(axis=2))
    keep = valid & (edge > _EPS)
    kept = keep.sum(axis=1)
    width_out = int(kept.max()) if n else 0
    out = np.zeros((n, width_out, 2), dtype=np.float64)
    if width_out:
        rows = np.broadcast_to(np.arange(n)[:, None], (n, width))
        pos = np.cumsum(keep, axis=1) - 1
        out[rows[keep], pos[keep]] = ring[keep]
    return out, kept.astype(np.int64)


def vertices_from_halfspaces_batch(A: np.ndarray, bias: np.ndarray,
                                   counts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Padded halfspaces -> bounded polygon vertices, per sample.

    Every vertex is the intersection of two edge lines, so all pairwise
    intersections are solved at once and filtered by feasibility, exactly as
    vertices_of_halfspaces does for one region.
    """
    A = np.asarray(A, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    n, width, _ = A.shape
    empty = (np.zeros((n, 0, 2), dtype=np.float64), np.zeros(n, dtype=np.int64))
    if width < 3:
        return empty
    left, right = np.triu_indices(width, 1)
    a1 = A[:, left]
    a2 = A[:, right]
    b1 = bias[:, left]
    b2 = bias[:, right]
    det = a1[..., 0] * a2[..., 1] - a1[..., 1] * a2[..., 0]
    usable = (np.abs(det) > 1e-12) & (left[None, :] < counts[:, None]) & (right[None, :] < counts[:, None])
    safe_det = np.where(usable, det, 1.0)
    x = (b1 * a2[..., 1] - b2 * a1[..., 1]) / safe_det
    y = (a1[..., 0] * b2 - a2[..., 0] * b1) / safe_det
    candidates = np.stack([x, y], axis=2)
    scale = np.abs(bias).max(axis=1) if width else np.zeros(n)
    tolerance = 1e-9 * np.maximum(1.0, scale)
    projected = candidates @ np.swapaxes(A, -1, -2)
    feasible = np.all(projected <= (bias + tolerance[:, None])[:, None, :], axis=2)
    keep = usable & feasible
    kept = keep.sum(axis=1)
    width_out = int(kept.max()) if n else 0
    points = np.zeros((n, width_out, 2), dtype=np.float64)
    if width_out:
        rows = np.broadcast_to(np.arange(n)[:, None], keep.shape)
        pos = np.cumsum(keep, axis=1) - 1
        points[rows[keep], pos[keep]] = candidates[keep]
    # A polygon needs three vertices; shorter rows stay empty.
    short = kept < 3
    if short.any():
        kept[short] = 0
        points[short] = 0.0
    return ordered_rings(points, kept)


def centroids_batch(vertices: np.ndarray, counts: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area centroid and signed area of each padded ring.

    -> (centres (N,2), signed areas (N,), ok (N,)) where ok marks the samples that are
    non-degenerate in the sense of `halfspaces.centroid`.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    n, width, _ = vertices.shape
    slots = np.arange(width)[None, :]
    valid = slots < counts[:, None]
    if width == 0:
        return np.zeros((n, 2)), np.zeros(n), np.zeros(n, dtype=bool)
    nxt = (slots + 1) % np.where(counts > 0, counts, 1)[:, None]
    x = vertices[..., 0]
    y = vertices[..., 1]
    x_next = np.take_along_axis(x, nxt, axis=1)
    y_next = np.take_along_axis(y, nxt, axis=1)
    cross = np.where(valid, x * y_next - x_next * y, 0.0)
    signed = 0.5 * _row_sums(cross, counts)
    ok = np.abs(signed) >= AREA_EPS
    safe = np.where(ok, signed, 1.0)
    cx = _row_sums((x + x_next) * cross, counts) / (6.0 * safe)
    cy = _row_sums((y + y_next) * cross, counts) / (6.0 * safe)
    return np.stack([cx, cy], axis=1), signed, ok


def areas_batch(vertices: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Unsigned polygon area of each padded ring, 0 below three vertices.

    Uses the same two dot products as \`halfspaces.area\`; a cross-product sum has a
    different rounding and the diagnostics compare these numbers exactly.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    out = np.zeros(vertices.shape[0], dtype=np.float64)
    for i, count in enumerate(counts):
        if count < 3:
            continue
        x = vertices[i, :int(count), 0]
        y = vertices[i, :int(count), 1]
        out[i] = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return out


def halfspaces_from_vertices_batch(vertices: np.ndarray, counts: np.ndarray
                                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Padded rings -> outward unit normals and offsets, one row per kept edge.

    -> (A (N,E,2), bias (N,E), edge counts (N,), ok (N,)). ok marks the samples whose
    ring yields at least three usable edges.
    """
    ring, ring_counts = ordered_rings(vertices, counts)
    n, width, _ = ring.shape
    if width == 0:
        return (np.zeros((n, 0, 2)), np.zeros((n, 0)), np.zeros(n, dtype=np.int64),
                np.zeros(n, dtype=bool))
    slots = np.arange(width)[None, :]
    valid = slots < ring_counts[:, None]
    nxt = (slots + 1) % np.where(ring_counts > 0, ring_counts, 1)[:, None]
    edge = np.take_along_axis(ring, nxt[..., None], axis=1) - ring
    lengths = np.sqrt((edge ** 2).sum(axis=2))
    keep = valid & (lengths > _EPS)
    kept = keep.sum(axis=1)
    normals = np.stack([edge[..., 1], -edge[..., 0]], axis=2) / np.where(keep, lengths, 1.0)[..., None]
    normals = np.where(keep[..., None], normals, 0.0)
    offsets = np.where(keep, (normals * ring).sum(axis=2), 0.0)
    norms = np.sqrt((normals ** 2).sum(axis=2))
    row_ok = norms > 1e-12
    scaled = normals / np.where(row_ok, norms, 1.0)[..., None]
    scaled_bias = offsets / np.where(row_ok, norms, 1.0)
    width_out = int(kept.max()) if n else 0
    out_a = np.zeros((n, width_out, 2), dtype=np.float64)
    out_b = np.zeros((n, width_out), dtype=np.float64)
    if width_out:
        rows = np.broadcast_to(np.arange(n)[:, None], keep.shape)
        pos = np.cumsum(keep, axis=1) - 1
        out_a[rows[keep], pos[keep]] = scaled[keep]
        out_b[rows[keep], pos[keep]] = scaled_bias[keep]
    ok = kept >= 3
    return out_a, out_b, kept.astype(np.int64), ok


def contains_batch(A: np.ndarray, bias: np.ndarray, counts: np.ndarray,
                   points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Whether each point lies inside its own padded region."""
    A = np.asarray(A, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    points = np.asarray(points, dtype=np.float64)
    values = (A @ points[:, :, None])[..., 0]
    limit = bias + tol
    inside = values <= limit
    slots = np.arange(A.shape[1])[None, :] < counts[:, None]
    return np.all(inside | (~slots), axis=1)


def patches_batch(blocked: np.ndarray, resolution_m: float, centres_m: np.ndarray,
                  crop_m: float, patch_size: int) -> np.ndarray:
    """Metric patches for many stations in one gather; outside the map stays blocked."""
    blocked = np.asarray(blocked)
    rows, cols = blocked.shape
    centres_m = np.atleast_2d(np.asarray(centres_m, dtype=np.float64))
    half = 0.5 * float(crop_m)
    step = float(crop_m) / float(patch_size)
    coords = (np.arange(patch_size) + 0.5) * step
    origin_x = centres_m[:, 0] - half
    origin_y = centres_m[:, 1] - half
    ci = np.floor((origin_x[:, None] + coords) / resolution_m).astype(np.int64)
    ri = np.floor((origin_y[:, None] + coords) / resolution_m).astype(np.int64)
    valid_c = (ci >= 0) & (ci < cols)
    valid_r = (ri >= 0) & (ri < rows)
    taken = blocked[np.clip(ri, 0, rows - 1)[:, :, None], np.clip(ci, 0, cols - 1)[:, None, :]]
    inside = valid_r[:, :, None] & valid_c[:, None, :]
    return np.where(inside, taken > 0, True).astype(np.uint8)
