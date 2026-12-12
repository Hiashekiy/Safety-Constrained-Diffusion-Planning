"""Ray features for the ray-centre algorithm: feature map, candidate centres, ray target.

Coordinates are patch cells: cell (row i, col j) sits at (x, y) = (j, i), the patch origin
is (W/2, H/2) and anything outside the patch counts as occupied. Pixel-centre alignment is
always align_corners=False.
"""
from __future__ import annotations

import math

import torch


def origin_pair(origin, reference):
    """Origin (2,) or (B,2) -> (B,2) on the reference dtype and device."""
    o = torch.as_tensor(origin, dtype=reference.dtype, device=reference.device)
    if o.dim() == 1:
        o = o.reshape(1, 2)
    return o


def d_eff_from_ranges(ranges, ray_margin_cells):
    """(B,R) ranges in cells -> (B,R) usable length clamp(range - margin, min=0).

    The margin is what keeps the candidate centre one cell short of the obstacle the ray
    hit, so a ray length of exactly the margin collapses to zero and the candidate sits
    on the origin.
    """
    r = torch.as_tensor(ranges)
    margin = torch.as_tensor(ray_margin_cells, dtype=r.dtype, device=r.device)
    return torch.clamp(r - margin, min=0.0)


def cand_centers(alpha, d_eff, dirs, origin):
    """alpha (B,), d_eff (B,R), dirs (B,R,2), origin (2,) or (B,2) -> (B,R,2).

    q_j = O + alpha * d_eff_j * u_j, so every candidate centre stays on its own ray and
    alpha is the fraction of the free length the network chose.
    """
    d_eff = torch.as_tensor(d_eff)
    dirs = torch.as_tensor(dirs, dtype=d_eff.dtype, device=d_eff.device)
    alpha = torch.as_tensor(alpha, dtype=d_eff.dtype, device=d_eff.device).reshape(-1, 1, 1)
    o = origin_pair(origin, d_eff).unsqueeze(1)
    return o + alpha * d_eff.unsqueeze(-1) * dirs


def ray_feature_map(dirs, ranges, grid_x, grid_y):
    """dirs (B,R,2), ranges (B,R) cells, grid_x/grid_y (B,H,W) -> (B,3,H,W).

    Channel 0/1: the (cos, sin) of the ray covering the pixel's polar angle, interpolated
    periodically and linearly over the ray angles (the last ray wraps onto the first).
    Channel 2: (along-ray usable length - pixel radius) / patch_size, clipped to [0, 1].
    Pixels within 1e-6 of the origin get zeros. The origin is the patch centre
    (W/2, H/2) as in contract section 2.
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
    ties the ray with the larger projection wins. alpha_star is the label centre's
    projection onto that ray divided by its usable length, clamped to [0, 1].
    """
    c = torch.as_tensor(label_center)
    d = torch.as_tensor(dirs, dtype=c.dtype, device=c.device)
    de = torch.as_tensor(d_eff, dtype=c.dtype, device=c.device)
    v = c - origin_pair(origin, c)
    vx, vy = v[:, 0:1], v[:, 1:2]
    proj = d[..., 0] * vx + d[..., 1] * vy
    perp = (d[..., 0] * vy - d[..., 1] * vx).abs()
    is_min = perp <= perp.min(dim=1, keepdim=True).values + 1e-9
    tie = torch.where(is_min, proj, torch.full_like(proj, float("-inf")))
    j_star = tie.argmax(dim=1)
    idx = j_star.unsqueeze(1)
    alpha = proj.gather(1, idx).squeeze(1) / de.gather(1, idx).squeeze(1).clamp_min(1e-6)
    return j_star, torch.clamp(alpha, 0.0, 1.0)
