"""Occupancy raster utilities: patch cropping, obstacle boundaries, distance field.

Cell (row i, col j) covers [j-0.5, j+0.5) x [i-0.5, i+0.5), so integer coordinates sit
at cell centres. Everything outside the map counts as occupied, which is why every crop
here pads with ones instead of zeros: a region must never be allowed to leave the frame.
"""
from __future__ import annotations

import numpy as np


def crop_padded_patch(occupancy, center_x, center_y, size=128):
    """A size x size patch centred on the integer cell (center_x, center_y).

    The crop is padded with ones (obstacle) wherever it leaves the map, so the four
    patch borders are always walls. This is the historical dataset crop
    (src/dataset/generate_dataset.py::get_padded_patch) with the same integer centre
    convention: the patch centre cell is (center_x, center_y) and the window covers
    [center - size/2, center + size/2) in both axes.
    """
    grid = np.asarray(occupancy)
    if grid.ndim != 2:
        raise ValueError("occupancy must be 2-D, got shape %r" % (grid.shape,))
    cx = int(center_x)
    cy = int(center_y)
    half = int(size) // 2
    h, w = grid.shape
    patch = np.ones((int(size), int(size)), dtype=grid.dtype)

    x_min = max(0, cx - half)
    x_max = min(w, cx + half)
    y_min = max(0, cy - half)
    y_max = min(h, cy + half)

    px_min = half - (cx - x_min)
    px_max = half + (x_max - cx)
    py_min = half - (cy - y_min)
    py_max = half + (y_max - cy)

    patch[py_min:py_max, px_min:px_max] = grid[y_min:y_max, x_min:x_max]
    return patch


def obstacle_boundary_points(occupancy):
    """(K, 2) integer (x, y) cells on the boundary of the occupied set, float64.

    A cell is on the boundary when it is occupied and at least one of its four
    orthogonal neighbours is not; the map edge counts as a free neighbour. Returns an
    empty (0, 2) array when nothing is occupied.
    """
    mask = np.asarray(occupancy, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("occupancy must be 2-D, got shape %r" % (mask.shape,))
    if not np.any(mask):
        return np.empty((0, 2), dtype=float)

    up = np.zeros_like(mask)
    down = np.zeros_like(mask)
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)

    up[1:, :] = mask[:-1, :]
    down[:-1, :] = mask[1:, :]
    left[:, 1:] = mask[:, :-1]
    right[:, :-1] = mask[:, 1:]

    interior = up & down & left & right
    boundary = mask & (~interior)

    ys, xs = np.where(boundary)
    return np.column_stack((xs, ys)).astype(float)


def distance_field_cells(occupancy, clip_cells=60, pad=1):
    """Euclidean distance to the nearest obstacle, in cells, clipped at clip_cells.

    The patch is padded with a one-cell obstacle frame before the transform, because a
    free cell on the border must not read as free space extending past the frame. Values
    are the distance from the cell centre to the nearest occupied cell centre, so a free
    cell next to an obstacle reads 1.0.
    """
    mask = np.asarray(occupancy) > 0
    if mask.ndim != 2:
        raise ValueError("occupancy must be 2-D, got shape %r" % (mask.shape,))
    from scipy import ndimage

    height, width = mask.shape
    padded = np.ones((height + 2 * int(pad), width + 2 * int(pad)), dtype=bool)
    padded[pad:pad + height, pad:pad + width] = mask
    dist = ndimage.distance_transform_edt(padded == 0)
    dist = dist[pad:pad + height, pad:pad + width]
    return np.clip(dist, 0.0, float(clip_cells))


def resample_occupancy_patch(occupancy, center_x, center_y, window_cells, size=128,
                             mode="bilinear"):
    """A size x size patch around the fractional cell (center_x, center_y).

    Unlike crop_padded_patch this accepts a fractional centre and a window that need not
    be size cells wide, so a trajectory station can be placed between cells and the crop
    can be resampled to the network's input size. Patch coordinate
    \`\`size / 2\`\` maps exactly onto (center_x, center_y), which keeps the station at the
    model's origin.

    mode "bilinear" interpolates between cell centres and thresholds at 0.5; mode
    "nearest" rounds to the nearest cell. Outside the map counts as occupied, so the
    border of the returned patch is a wall.
    """
    grid = np.asarray(occupancy, dtype=float)
    if grid.ndim != 2:
        raise ValueError("occupancy must be 2-D, got shape %r" % (grid.shape,))
    size = int(size)
    window = float(window_cells)
    if window <= 0.0:
        raise ValueError("window_cells must be positive, got %r" % (window_cells,))

    h, w = grid.shape
    step = window / float(size)
    offsets = (np.arange(size, dtype=float) - 0.5 * size) * step
    xs = float(center_x) + offsets
    ys = float(center_y) + offsets

    if mode == "nearest":
        xi = np.rint(xs).astype(np.int64)
        yi = np.rint(ys).astype(np.int64)
        valid_x = (xi >= 0) & (xi < w)
        valid_y = (yi >= 0) & (yi < h)
        valid = valid_y[:, None] & valid_x[None, :]
        clipped = grid[np.clip(yi, 0, h - 1)][:, np.clip(xi, 0, w - 1)]
        values = np.where(valid, clipped, 1.0)
    elif mode == "bilinear":
        x0 = np.floor(xs)
        y0 = np.floor(ys)
        tx = xs - x0
        ty = ys - y0
        x1 = x0 + 1.0
        y1 = y0 + 1.0
        x0i = np.clip(x0.astype(np.int64), 0, w - 1)
        x1i = np.clip(x1.astype(np.int64), 0, w - 1)
        y0i = np.clip(y0.astype(np.int64), 0, h - 1)
        y1i = np.clip(y1.astype(np.int64), 0, h - 1)
        top = grid[y0i][:, x0i] * (1.0 - tx) + grid[y0i][:, x1i] * tx
        bottom = grid[y1i][:, x0i] * (1.0 - tx) + grid[y1i][:, x1i] * tx
        values = top * (1.0 - ty)[:, None] + bottom * ty[:, None]
        valid_x = (xs >= 0.0) & (xs <= w - 1.0)
        valid_y = (ys >= 0.0) & (ys <= h - 1.0)
        valid = valid_y[:, None] & valid_x[None, :]
        values = np.where(valid, values, 1.0)
    else:
        raise ValueError("mode must be 'bilinear' or 'nearest', got %r" % (mode,))

    return (values > 0.5).astype(np.uint8) if mode == "bilinear" else values.astype(np.uint8)
