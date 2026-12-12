"""Patch geometry shared by the vendored ray_iris package.

Merges Neural-IRIS geometry.py (parse_neural_iris_output,
extract_obstacle_boundary_points, get_ellipse_points, render_soft_ellipse_mask) with
ray_geometry.py (ray features and ellipse geometry in torch). Coordinates are patch
cells: cell (row i, col j) sits at (x, y) = (j, i), the patch origin is (W/2, H/2) and
anything outside the patch counts as occupied. Pixel-centre alignment is always
align_corners=False.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F



def parse_neural_iris_output(pred_data, patch_size=128):
    if isinstance(pred_data, torch.Tensor):
        pred = pred_data.detach().cpu().numpy()
    else:
        pred = np.asarray(pred_data)

    dx, dy, a, b, sin_t, cos_t = pred

    center_x = (patch_size / 2.0) + dx
    center_y = (patch_size / 2.0) + dy
    c = np.array([center_x, center_y])

    r_mat = np.array([
        [cos_t, -sin_t],
        [sin_t, cos_t],
    ])

    lambda_mat = np.array([
        [1.0 / (a + 1e-4), 0],
        [0, 1.0 / (b + 1e-4)],
    ])

    p_mat = r_mat @ lambda_mat @ r_mat.T
    return p_mat, c


def extract_obstacle_boundary_points(obs_mask):
    mask = np.asarray(obs_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("obs_mask must be a 2D array")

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


def extract_boundary_points_batch(masks):
    """Boundary pixels of a stack of occupancy masks, padded for batched work.

    -> (points (N, P, 2) float64 as (x, y), counts (N,) int64). Row n carries the
    first counts[n] entries; the order is the one extract_obstacle_boundary_points
    returns for a single mask (row-major `np.nonzero`).
    """
    m = np.asarray(masks) > 0
    if m.ndim != 3:
        raise ValueError("masks must be a 3-D stack, got shape %r" % (m.shape,))
    n, h, w = m.shape
    padded = np.zeros((n, h + 2, w + 2), dtype=bool)
    padded[:, 1:-1, 1:-1] = m
    interior = (padded[:, :-2, 1:-1] & padded[:, 2:, 1:-1]
                & padded[:, 1:-1, :-2] & padded[:, 1:-1, 2:])
    boundary = m & ~interior
    counts = boundary.reshape(n, -1).sum(axis=1).astype(np.int64)
    pmax = int(counts.max()) if n else 0
    points = np.zeros((n, pmax, 2), dtype=np.float64)
    if pmax:
        rows, flat = np.nonzero(boundary.reshape(n, -1))
        offsets = np.concatenate(([0], np.cumsum(counts)[:-1]))
        slot = np.arange(rows.size) - offsets[rows]
        points[rows, slot, 0] = flat % w
        points[rows, slot, 1] = flat // w
    return points, counts


def parse_neural_iris_outputs(vecs, patch_size=128):
    """(N,6) [dx, dy, a, b, sin, cos] -> (P (N,2,2) quadratic form, centres (N,2)).

    Batched parse_neural_iris_output; the 2x2 products keep the scalar order so the
    entries are bit-identical.
    """
    v = np.asarray(vecs, dtype=np.float64)
    if v.ndim == 1:
        v = v[None, :]
    half = float(patch_size) / 2.0
    sin_t, cos_t = v[:, 4], v[:, 5]
    a, b = v[:, 2] + 1e-4, v[:, 3] + 1e-4
    n = v.shape[0]
    r = np.zeros((n, 2, 2), dtype=np.float64)
    r[:, 0, 0] = cos_t
    r[:, 0, 1] = -sin_t
    r[:, 1, 0] = sin_t
    r[:, 1, 1] = cos_t
    lam = np.zeros((n, 2, 2), dtype=np.float64)
    lam[:, 0, 0] = 1.0 / a
    lam[:, 1, 1] = 1.0 / b
    p_mat = r @ lam @ np.swapaxes(r, -1, -2)
    centre = np.stack([half + v[:, 0], half + v[:, 1]], axis=1)
    return p_mat, centre


def get_ellipse_points(p_mat, c, scale=1.0, num_points=100):
    theta = np.linspace(0, 2 * np.pi, num_points)
    unit_circle = np.array([np.cos(theta), np.sin(theta)])
    try:
        p_inv = np.linalg.inv(p_mat)
        ellipse_points = ((scale * p_inv) @ unit_circle).T + c
        return ellipse_points
    except np.linalg.LinAlgError:
        return np.zeros((num_points, 2))


def render_soft_ellipse_mask(preds, grid_x, grid_y, size=128, temperature=10.0):
    batch_size = preds.shape[0]

    center_x = (size / 2.0) + preds[:, 0].view(batch_size, 1, 1)
    center_y = (size / 2.0) + preds[:, 1].view(batch_size, 1, 1)

    dx = grid_x[:batch_size] - center_x
    dy = grid_y[:batch_size] - center_y

    a_axis = preds[:, 2].view(batch_size, 1, 1) + 1e-4
    b_axis = preds[:, 3].view(batch_size, 1, 1) + 1e-4
    sin_t = preds[:, 4].view(batch_size, 1, 1)
    cos_t = preds[:, 5].view(batch_size, 1, 1)

    rx = dx * cos_t + dy * sin_t
    ry = -dx * sin_t + dy * cos_t

    eq = (rx / a_axis) ** 2 + (ry / b_axis) ** 2
    return torch.sigmoid(temperature * (1.0 - eq))


def _origin_pair(origin, ref):
    """Origin (2,) or (B,2) -> (B,2) on ref dtype/device."""
    o = torch.as_tensor(origin, dtype=ref.dtype, device=ref.device)
    if o.dim() == 1:
        o = o.reshape(1, 2)
    return o


def d_eff_from_ranges(ranges, ray_margin_cells):
    """(B,R) [cell] -> (B,R) net usable length clamp(ranges - margin, min=0)."""
    r = torch.as_tensor(ranges)
    margin = torch.as_tensor(ray_margin_cells, dtype=r.dtype, device=r.device)
    return torch.clamp(r - margin, min=0.0)


def cand_centers(alpha, d_eff, dirs, origin):
    """alpha (B,), d_eff (B,R), dirs (B,R,2), origin (2,) or (B,2) -> (B,R,2).

    q_j = O + alpha * d_eff_j * u_j, so the candidate centre stays on its ray.
    """
    d_eff = torch.as_tensor(d_eff)
    dirs = torch.as_tensor(dirs, dtype=d_eff.dtype, device=d_eff.device)
    alpha = torch.as_tensor(alpha, dtype=d_eff.dtype, device=d_eff.device).reshape(-1, 1, 1)
    o = _origin_pair(origin, d_eff).unsqueeze(1)
    return o + alpha * d_eff.unsqueeze(-1) * dirs


def ray_feature_map(dirs, ranges, grid_x, grid_y):
    """dirs (B,R,2), ranges (B,R) [cell], grid_x/grid_y (B,H,W) -> (B,3,H,W).

    Channel 0/1: the (cos, sin) of the ray covering the pixel's polar angle,
    interpolated periodically and linearly over the ray angles (the last ray wraps onto
    the first). Channel 2: (along-ray usable length - pixel radius) / patch_size,
    clipped to [0, 1]. Pixels within 1e-6 of the origin get zeros. The origin is the
    patch centre (W/2, H/2) as in contract section 2.
    """
    gx = grid_x if torch.is_tensor(grid_x) else torch.as_tensor(grid_x)
    gy = grid_y if torch.is_tensor(grid_y) else torch.as_tensor(grid_y)
    dtype, device = gx.dtype, gx.device
    d = torch.as_tensor(dirs, dtype=dtype, device=device)
    r = torch.as_tensor(ranges, dtype=dtype, device=device)
    B, R = d.shape[0], d.shape[1]
    H, W = int(gx.shape[-2]), int(gx.shape[-1])
    n_pix = H * W
    patch = float(max(H, W))
    ox, oy = 0.5 * float(W), 0.5 * float(H)

    dx = gx - ox
    dy = gy - oy
    radius = torch.sqrt(dx * dx + dy * dy).reshape(B, n_pix)
    psi = torch.remainder(torch.atan2(dy, dx), 2.0 * math.pi).reshape(B, n_pix)

    phi = torch.remainder(torch.atan2(d[..., 1], d[..., 0]), 2.0 * math.pi)
    phi_sorted, order = torch.sort(phi, dim=1)
    cos_s = d[..., 0].gather(1, order)
    sin_s = d[..., 1].gather(1, order)
    rng_s = r.gather(1, order)

    hi = torch.searchsorted(phi_sorted.contiguous(), psi.contiguous()) % R
    lo = (hi - 1) % R
    phi_lo = phi_sorted.gather(1, lo)
    phi_hi = phi_sorted.gather(1, hi)
    phi_hi = torch.where(hi == 0, phi_hi + 2.0 * math.pi, phi_hi)
    psi_adj = torch.where(psi < phi_lo, psi + 2.0 * math.pi, psi)
    span = (phi_hi - phi_lo).clamp_min(1e-12)
    frac = ((psi_adj - phi_lo) / span).clamp(0.0, 1.0)

    c = cos_s.gather(1, lo) + frac * (cos_s.gather(1, hi) - cos_s.gather(1, lo))
    s = sin_s.gather(1, lo) + frac * (sin_s.gather(1, hi) - sin_s.gather(1, lo))
    avail = rng_s.gather(1, lo) + frac * (rng_s.gather(1, hi) - rng_s.gather(1, lo))
    ch2 = torch.clamp((avail - radius) / patch, 0.0, 1.0)

    keep = 1.0 - (radius < 1e-6).to(dtype)
    return torch.stack([c * keep, s * keep, ch2 * keep], dim=1).reshape(B, 3, H, W)


def direction_target(label_center, dirs, d_eff, origin):
    """label_center (B,2) -> (j_star (B,) long, alpha_star (B,)).

    j_star minimises the perpendicular offset from the label centre to the ray; among
    ties the ray with the larger projection wins.
    """
    c = torch.as_tensor(label_center)
    d = torch.as_tensor(dirs, dtype=c.dtype, device=c.device)
    de = torch.as_tensor(d_eff, dtype=c.dtype, device=c.device)
    v = c - _origin_pair(origin, c)
    vx, vy = v[:, 0:1], v[:, 1:2]
    proj = d[..., 0] * vx + d[..., 1] * vy
    perp = (d[..., 0] * vy - d[..., 1] * vx).abs()
    is_min = perp <= perp.min(dim=1, keepdim=True).values + 1e-9
    tie = torch.where(is_min, proj, torch.full_like(proj, float("-inf")))
    j_star = tie.argmax(dim=1)
    idx = j_star.unsqueeze(1)
    alpha = proj.gather(1, idx).squeeze(1) / de.gather(1, idx).squeeze(1).clamp_min(1e-6)
    return j_star, torch.clamp(alpha, 0.0, 1.0)


def ellipse_template_points(center, a, b, theta, template):
    """center (B,R,2), a/b/theta (B,), template (K,2) -> (B,R,K,2)."""
    c = torch.as_tensor(center)
    dtype, device = c.dtype, c.device
    a = torch.as_tensor(a, dtype=dtype, device=device).reshape(-1, 1)
    b = torch.as_tensor(b, dtype=dtype, device=device).reshape(-1, 1)
    theta = torch.as_tensor(theta, dtype=dtype, device=device)
    tpl = torch.as_tensor(template, dtype=dtype, device=device).reshape(1, -1, 2)
    B = c.shape[0]
    local = tpl.unsqueeze(1) * torch.stack([a, b], dim=-1).reshape(B, 1, 1, 2)
    ct = torch.cos(theta).reshape(B, 1, 1, 1)
    st = torch.sin(theta).reshape(B, 1, 1, 1)
    lx, ly = local[..., 0:1], local[..., 1:2]
    rotated = torch.cat([ct * lx - st * ly, st * lx + ct * ly], dim=-1)
    return rotated + c.unsqueeze(2)


def ellipse_soft_mask(center, a, b, theta, grid_x, grid_y, temperature):
    """center (B,2) -> (B,H,W); sigmoid(temperature * (1 - rho)) like geometry.py."""
    c = torch.as_tensor(center)
    dtype, device = c.dtype, c.device
    gx = torch.as_tensor(grid_x, dtype=dtype, device=device)
    gy = torch.as_tensor(grid_y, dtype=dtype, device=device)
    a = torch.as_tensor(a, dtype=dtype, device=device).reshape(-1, 1, 1) + 1e-4
    b = torch.as_tensor(b, dtype=dtype, device=device).reshape(-1, 1, 1) + 1e-4
    theta = torch.as_tensor(theta, dtype=dtype, device=device).reshape(-1, 1, 1)
    dx = gx - c[:, 0:1, None]
    dy = gy - c[:, 1:2, None]
    rx = dx * torch.cos(theta) + dy * torch.sin(theta)
    ry = -dx * torch.sin(theta) + dy * torch.cos(theta)
    rho = (rx / a) ** 2 + (ry / b) ** 2
    return torch.sigmoid(temperature * (1.0 - rho))


def sample_scalar(field, points):
    """field (B,1,H,W) -> points (B,...,2) -> (B,...), bilinear, align_corners=False.

    Positions outside the patch read 0 (the outside counts as occupied), the same
    convention as PathSafe-Ellipse/ellipsenet/geometry/sampling.py::sample_sdf.
    """
    f = field if torch.is_tensor(field) else torch.as_tensor(field)
    if not f.is_floating_point():
        f = f.float()
    f = f.reshape(f.shape[0], 1, f.shape[-2], f.shape[-1])
    p = torch.as_tensor(points, dtype=f.dtype, device=f.device)
    B = p.shape[0]
    H, W = int(f.shape[-2]), int(f.shape[-1])
    flat = p.reshape(B, -1, 2)
    x, y = flat[..., 0], flat[..., 1]
    inside = (x >= 0.0) & (x <= W - 1.0) & (y >= 0.0) & (y <= H - 1.0)
    gx = 2.0 * (x + 0.5) / float(W) - 1.0
    gy = 2.0 * (y + 0.5) / float(H) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
    val = F.grid_sample(f, grid, mode="bilinear", padding_mode="border",
                        align_corners=False)[:, 0].reshape(B, -1)
    val = torch.where(inside, val, torch.zeros_like(val))
    return val.reshape(*p.shape[:-1])
