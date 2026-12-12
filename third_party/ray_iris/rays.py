"""Supercover DDA ray casting on a 2-D occupancy grid.

Implements contract section 3 of docs/ray_contract.md. A cell (i, j) -- row i,
column j -- covers [j-0.5, j+0.5) x [i-0.5, i+0.5), so integer coordinates sit
at cell centres. The ray starts at origin (a cell centre) and walks the grid in
supercover order; the reported range is the distance to the boundary of the
first occupied cell, minus half a cell.
"""

import numpy as np

_TIE = 1e-12
"""Tolerance deciding x-first vs y-first steps, matched to
PathSafe-Ellipse/ellipsenet/geometry/exact.py::supercover_ray_cast."""


def _dirs(num_rays, angle_offset):
    phi = float(angle_offset) + 2.0 * np.pi * np.arange(int(num_rays), dtype=np.float64) / float(num_rays)
    return np.stack((np.cos(phi), np.sin(phi)), axis=1)


def _exit_param(shape, origin, ux, uy):
    """Parameter at which the ray leaves the frame [-0.5, W-0.5) x [-0.5, H-0.5)."""
    h, w = shape
    ox = float(origin[0])
    oy = float(origin[1])
    t = float("inf")
    if ux > 0.0:
        t = min(t, (w - 0.5 - ox) / ux)
    elif ux < 0.0:
        t = min(t, (-0.5 - ox) / ux)
    if uy > 0.0:
        t = min(t, (h - 0.5 - oy) / uy)
    elif uy < 0.0:
        t = min(t, (-0.5 - oy) / uy)
    return t


def _dda_hit(occ, x0, y0, ux, uy):
    """Ray parameter entering the first occupied cell, or +inf when never hit."""
    h, w = occ.shape
    ix = int(round(x0))
    iy = int(round(y0))
    if ix < 0 or iy < 0 or ix >= w or iy >= h:
        return float("inf")
    if occ[iy, ix]:
        return 0.0

    step_x = 1 if ux > _TIE else (-1 if ux < -_TIE else 0)
    step_y = 1 if uy > _TIE else (-1 if uy < -_TIE else 0)
    inf = float("inf")
    t_delta_x = 1.0 / abs(ux) if step_x else inf
    t_delta_y = 1.0 / abs(uy) if step_y else inf
    t_max_x = ((ix + 0.5 * step_x) - x0) / ux if step_x else inf
    t_max_y = ((iy + 0.5 * step_y) - y0) / uy if step_y else inf

    for _ in range(2 * (h + w) + 8):
        if t_max_x < t_max_y - _TIE:
            t = t_max_x
            ix += step_x
            t_max_x += t_delta_x
            if ix < 0 or ix >= w:
                return inf
            if occ[iy, ix]:
                return t
        elif t_max_y < t_max_x - _TIE:
            t = t_max_y
            iy += step_y
            t_max_y += t_delta_y
            if iy < 0 or iy >= h:
                return inf
            if occ[iy, ix]:
                return t
        else:
            # Exact corner crossing: both orthogonal cells must be inspected.
            t = t_max_x
            side_a = 0 <= ix + step_x < w and occ[iy, ix + step_x]
            side_b = 0 <= iy + step_y < h and occ[iy + step_y, ix]
            if side_a or side_b:
                return t
            ix += step_x
            iy += step_y
            t_max_x += t_delta_x
            t_max_y += t_delta_y
            if ix < 0 or ix >= w or iy < 0 or iy >= h:
                return inf
            if occ[iy, ix]:
                return t
    return inf


def cast_rays_detail(occupancy, origin=(64.0, 64.0), num_rays=32, angle_offset=0.0):
    """-> (dirs (R,2) float64, t_hit (R,) float64, t_exit (R,) float64, ranges (R,) float64).

    t_hit is +inf when the ray never enters an occupied cell.
    """
    occ = np.asarray(occupancy) > 0
    if occ.ndim != 2:
        raise ValueError("occupancy must be 2-D, got shape %r" % (occ.shape,))
    dirs = _dirs(num_rays, angle_offset)
    t_hit = np.empty(dirs.shape[0], dtype=np.float64)
    t_exit = np.empty(dirs.shape[0], dtype=np.float64)
    for k in range(dirs.shape[0]):
        ux = float(dirs[k, 0])
        uy = float(dirs[k, 1])
        t_exit[k] = _exit_param(occ.shape, origin, ux, uy)
        t_hit[k] = _dda_hit(occ, float(origin[0]), float(origin[1]), ux, uy)
    ranges = np.maximum(np.minimum(t_hit, t_exit) - 0.5, 0.0)
    return dirs, t_hit, t_exit, ranges


def cast_rays(occupancy, origin=(64.0, 64.0), num_rays=32, angle_offset=0.0):
    """-> (dirs (R,2) float64, ranges (R,) float64).

    dirs[k] = (cos phi_k, sin phi_k) with phi_k = angle_offset + 2*pi*k/num_rays.
    ranges[k] = max(min(t_hit, t_exit) - 0.5, 0): the longest stretch along the ray
    that is still free, in cells. t_hit is the DDA parameter entering the first
    occupied cell (+inf when there is none) and t_exit the parameter leaving the
    patch frame.
    """
    dirs, _t_hit, _t_exit, ranges = cast_rays_detail(
        occupancy, origin=origin, num_rays=num_rays, angle_offset=angle_offset
    )
    return dirs, ranges


_SEQUENCE_CACHE: dict = {}
"""(shape, origin, num_rays, angle_offset) -> visit lists; the walk is occupancy free."""


def _cell_sequences(shape, origin, num_rays, angle_offset=0.0):
    """The cells `_dda_hit` inspects, in its own order, shared by every patch of a shape.

    -> (cells (R,L,2) int32 as (row, col), params (R,L) float64, valid (R,L) bool,
        t_exit (R,) float64). Row k, column j is the j-th cell the scalar walk visits and
    params[k, j] is the parameter it reports when that cell is occupied. The visit order
    depends only on the geometry, never on the occupancy, so one table serves all
    patches; padding rows carry valid=False.

    The scalar walk is reproduced step for step, including the exact-corner branch,
    which visits the two orthogonal cells at the corner parameter before advancing.
    """
    key = (int(shape[0]), int(shape[1]), float(origin[0]), float(origin[1]),
           int(num_rays), float(angle_offset))
    cached = _SEQUENCE_CACHE.get(key)
    if cached is not None:
        return cached

    h, w = int(shape[0]), int(shape[1])
    x0, y0 = float(origin[0]), float(origin[1])
    ix0, iy0 = int(round(x0)), int(round(y0))
    dirs = _dirs(num_rays, angle_offset)
    t_exit = np.empty(num_rays, dtype=np.float64)
    inf = float("inf")
    max_steps = 2 * (h + w) + 8
    visits = []

    for k in range(num_rays):
        ux = float(dirs[k, 0])
        uy = float(dirs[k, 1])
        t_exit[k] = _exit_param((h, w), (x0, y0), ux, uy)
        seq = []
        if 0 <= ix0 < w and 0 <= iy0 < h:
            seq.append((0.0, iy0, ix0))
            step_x = 1 if ux > _TIE else (-1 if ux < -_TIE else 0)
            step_y = 1 if uy > _TIE else (-1 if uy < -_TIE else 0)
            t_delta_x = 1.0 / abs(ux) if step_x else inf
            t_delta_y = 1.0 / abs(uy) if step_y else inf
            t_max_x = ((ix0 + 0.5 * step_x) - x0) / ux if step_x else inf
            t_max_y = ((iy0 + 0.5 * step_y) - y0) / uy if step_y else inf
            ix, iy = ix0, iy0
            for _ in range(max_steps):
                if t_max_x < t_max_y - _TIE:
                    t = t_max_x
                    ix += step_x
                    t_max_x += t_delta_x
                    if ix < 0 or ix >= w:
                        break
                    seq.append((t, iy, ix))
                elif t_max_y < t_max_x - _TIE:
                    t = t_max_y
                    iy += step_y
                    t_max_y += t_delta_y
                    if iy < 0 or iy >= h:
                        break
                    seq.append((t, iy, ix))
                else:
                    t = t_max_x
                    if 0 <= ix + step_x < w:
                        seq.append((t, iy, ix + step_x))
                    if 0 <= iy + step_y < h:
                        seq.append((t, iy + step_y, ix))
                    ix += step_x
                    iy += step_y
                    t_max_x += t_delta_x
                    t_max_y += t_delta_y
                    if ix < 0 or ix >= w or iy < 0 or iy >= h:
                        break
                    seq.append((t, iy, ix))

        visits.append(seq)

    length = max((len(s) for s in visits), default=1) or 1
    cells = np.zeros((num_rays, length, 2), dtype=np.int32)
    params = np.full((num_rays, length), inf, dtype=np.float64)
    valid = np.zeros((num_rays, length), dtype=bool)
    for k, seq in enumerate(visits):
        for j, (t, row, col) in enumerate(seq):
            cells[k, j] = (row, col)
            params[k, j] = t
            valid[k, j] = True

    table = (cells, params, valid, t_exit)
    _SEQUENCE_CACHE[key] = table
    return table


def cast_rays_batch(occupancy, origin=(64.0, 64.0), num_rays=32, angle_offset=0.0):
    """Stack helper: occupancy (N,H,W) -> (dirs (R,2), ranges (N,R)). Same semantics.

    Bit-identical to a loop over cast_rays: it gathers the occupancy of every cell the
    scalar walk would inspect (one shared visit table per patch shape) and takes the
    first occupied cell along each ray.
    """
    occ = np.asarray(occupancy)
    if occ.ndim != 3:
        raise ValueError("occupancy stack must be 3-D, got shape %r" % (occ.shape,))
    dirs = _dirs(num_rays, angle_offset)
    solid = occ > 0
    n, h, w = solid.shape
    if n == 0:
        return dirs, np.zeros((0, dirs.shape[0]), dtype=np.float64)

    cells, params, valid, t_exit = _cell_sequences((h, w), origin, num_rays, angle_offset)
    hit = solid[:, cells[..., 0], cells[..., 1]] & valid[None, :, :]
    first = hit.argmax(axis=2)
    t_hit = np.take_along_axis(np.broadcast_to(params, (n,) + params.shape),
                               first[..., None], axis=2)[..., 0]
    ranges = np.where(hit.any(axis=2), t_hit, np.inf)
    ranges = np.maximum(np.minimum(ranges, t_exit[None, :]) - 0.5, 0.0)
    return dirs, ranges
