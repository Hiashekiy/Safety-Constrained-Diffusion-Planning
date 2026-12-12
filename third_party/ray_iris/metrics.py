"""Shared metrics for the ray-initialised ellipse experiment.

Both scripts/train/train_ray_ellipse.py and scripts/train/evaluate_ray_ellipse.py call
these functions, so the training log and the test comparison cannot drift apart.

Predictions always use the (B, 6) layout [dx, dy, a, b, sin, cos] of
geometry.parse_neural_iris_output: the centre is (patch/2 + dx, patch/2 + dy), a and b
are the semi-axes in cells and (sin, cos) is the orientation.

cell (row i, col j) covers [j-0.5, j+0.5) x [i-0.5, i+0.5), so integer coordinates sit
at cell centres (contract section 2).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .geometry import render_soft_ellipse_mask

PATCH_SIZE = 128
ORIGIN = 64.0
NUM_RAYS = 32

METRIC_KEYS = (
    "center_error_px",
    "center_reachable_px",
    "axis_error_px",
    "angle_error_deg",
    "iou_percent",
    "collision_rate",
    "center_safe_rate",
)


def make_grid(size=PATCH_SIZE, device=None):
    """Pixel-coordinate grids, each (1, H, W), built once per process.

    ray_geometry.ray_feature_map broadcasts only in the batch dimension of its gathers,
    not through torch.searchsorted, so a batch expands this grid with .expand(B, -1, -1)
    (a view) and render_soft_ellipse_mask broadcasts it through grid_x[:B].
    """
    idx = torch.arange(size, dtype=torch.float32, device=device)
    gy, gx = torch.meshgrid(idx, idx, indexing="ij")
    return gx.reshape(1, size, size), gy.reshape(1, size, size)


def ray_dirs_tensor(num_rays=NUM_RAYS, device=None, dtype=torch.float32):
    """(R, 2) unit directions phi_k = 2*pi*k/R, the same set model.ray_dirs holds."""
    ang = 2.0 * math.pi * torch.arange(num_rays, dtype=dtype, device=device) / float(num_rays)
    return torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)


def center_reachable_px(label_center, dirs=None, origin=ORIGIN):
    """Lower bound on the achievable centre error, in cells, one value per sample.

    A ray-model centre must lie on one of the R rays through the patch centre, so the
    component of (label_center - origin) perpendicular to its ray is unreachable no
    matter how good the network is. This is min_j |cross(u_j, v)|, the perpendicular
    distance from the label centre to the nearest ray (contract section 9.4).

    label_center is (N, 2) in absolute patch cells; returns (N,) float64.
    """
    c = label_center.detach().cpu().numpy() if torch.is_tensor(label_center) else np.asarray(label_center)
    c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
    if dirs is None:
        phi = 2.0 * np.pi * np.arange(NUM_RAYS, dtype=np.float64) / float(NUM_RAYS)
        dirs = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    else:
        dirs = dirs.detach().cpu().numpy() if torch.is_tensor(dirs) else np.asarray(dirs, dtype=np.float64)
    v = c - float(origin)
    cross = dirs[:, 0][None, :] * v[:, 1:2] - dirs[:, 1][None, :] * v[:, 0:1]   # (N, R)
    return np.abs(cross).min(axis=1)


def ellipse_cell_min_quadratic(center, a, b, theta, cell_x, cell_y):
    """Exact min of the ellipse quadratic form over each closed unit cell square.

    The ellipse is {(x - c)^T M (x - c) <= 1} with M = R diag(1/a^2, 1/b^2) R^T, which is
    strictly convex (M is positive definite), so its minimum over a box is attained
    either at the interior stationary point or on the box boundary. Here the box is the
    cell square [cell_x - 0.5, cell_x + 0.5] x [cell_y - 0.5, cell_y + 0.5]: the interior
    case is the ellipse centre being inside the cell (value 0), and on each of the four
    edges the quadratic is univariate, so its minimum is the clamped stationary point.
    Taking the minimum over the four edges is therefore exact, not sampled. The two
    axes cannot be minimised independently because the rotated form has an m12 term.

    Returns (K,) float64 minima; values <= 1 mean the cell touches the ellipse.
    """
    ca, sa = math.cos(theta), math.sin(theta)
    ia, ib = 1.0 / (a * a), 1.0 / (b * b)
    m11 = ca * ca * ia + sa * sa * ib
    m12 = ca * sa * (ia - ib)
    m22 = sa * sa * ia + ca * ca * ib

    dx = np.asarray(cell_x, dtype=np.float64) - center[0]
    dy = np.asarray(cell_y, dtype=np.float64) - center[1]
    gx = m11 * dx + m12 * dy
    gy = m12 * dx + m22 * dy
    q0 = dx * gx + dy * gy

    best = np.where((np.abs(dx) <= 0.5) & (np.abs(dy) <= 0.5), 0.0, np.inf)
    for t in (0.5, -0.5):
        # Edge p_x = t with p_y free, then the clamp keeps p_y inside the cell.
        py = np.clip(-(m12 * t + gy) / m22, -0.5, 0.5)
        q = m11 * t * t + 2.0 * m12 * t * py + m22 * py * py + 2.0 * t * gx + 2.0 * py * gy + q0
        best = np.minimum(best, q)
        # Edge p_y = t with p_x free.
        px = np.clip(-(m12 * t + gx) / m11, -0.5, 0.5)
        q = m11 * px * px + 2.0 * m12 * px * t + m22 * t * t + 2.0 * px * gx + 2.0 * t * gy + q0
        best = np.minimum(best, q)
    return best


def ellipse_collision_flags(center, a, b, theta, occ):
    """Exact ellipse/obstacle intersection flags.

    center (N, 2) absolute cells, a/b/theta (N,), occ (N, H, W) bool. For every obstacle
    cell inside the ellipse bounding box the quadratic form is minimised analytically
    (see ellipse_cell_min_quadratic); a sample collides when that minimum is <= 1.
    """
    center = np.asarray(center, dtype=np.float64).reshape(-1, 2)
    a = np.maximum(np.asarray(a, dtype=np.float64).reshape(-1), 1e-3)
    b = np.maximum(np.asarray(b, dtype=np.float64).reshape(-1), 1e-3)
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    occ = np.asarray(occ) > 0
    n, h, w = occ.shape

    flags = np.zeros(n, dtype=bool)
    worst = np.full(n, np.inf)
    for i in range(n):
        ca, sa = math.cos(theta[i]), math.sin(theta[i])
        ex = math.sqrt(a[i] * a[i] * ca * ca + b[i] * b[i] * sa * sa)
        ey = math.sqrt(a[i] * a[i] * sa * sa + b[i] * b[i] * ca * ca)
        cx, cy = center[i]
        x_lo = max(int(math.ceil(cx - ex - 0.5)), 0)
        x_hi = min(int(math.floor(cx + ex + 0.5)), w - 1)
        y_lo = max(int(math.ceil(cy - ey - 0.5)), 0)
        y_hi = min(int(math.floor(cy + ey + 0.5)), h - 1)
        if x_hi < x_lo or y_hi < y_lo:
            continue
        ys, xs = np.nonzero(occ[i, y_lo:y_hi + 1, x_lo:x_hi + 1])
        if xs.size == 0:
            continue
        q = ellipse_cell_min_quadratic((cx, cy), a[i], b[i], theta[i],
                                       xs.astype(np.float64) + x_lo,
                                       ys.astype(np.float64) + y_lo)
        q_min = float(q.min())
        worst[i] = q_min
        flags[i] = q_min <= 1.0
    return flags, worst


def ellipse_center_safe_flags(center, occ):
    """Centre-inside-free-space flags: the cell containing the predicted centre is free."""
    center = np.asarray(center, dtype=np.float64).reshape(-1, 2)
    occ = np.asarray(occ) > 0
    n, h, w = occ.shape
    safe = np.zeros(n, dtype=bool)
    js = np.floor(center[:, 0] + 0.5).astype(np.int64)
    is_ = np.floor(center[:, 1] + 0.5).astype(np.int64)
    inside = (js >= 0) & (js < w) & (is_ >= 0) & (is_ < h)
    idx = np.nonzero(inside)[0]
    safe[idx] = ~occ[idx, is_[idx], js[idx]]
    return safe


def _occ_chunk(occ, lo, hi):
    chunk = occ[lo:hi]
    if torch.is_tensor(chunk):
        chunk = chunk.detach().cpu().numpy()
    chunk = np.asarray(chunk)
    if chunk.ndim == 4:
        chunk = chunk[:, 0]
    return chunk > 0


def _to_numpy(x):
    return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def evaluate_predictions(pred, target, occ, grid_x, grid_y, dirs=None,
                         chunk=512, temperature=100.0, patch_size=PATCH_SIZE):
    """All seven head-line metrics for one model; used by the trainer and the evaluator.

    pred/target are (N, 6) tensors or arrays in [dx, dy, a, b, sin, cos]; occ is
    (N, H, W) or (N, 1, H, W) of anything truthy; grid_x/grid_y are (1, H, W).
    Percent-valued entries follow the baseline script: iou_percent and collision_rate
    and center_safe_rate are all in [0, 100].
    """
    n = int(pred.shape[0])
    grid_x = grid_x if torch.is_tensor(grid_x) else torch.as_tensor(grid_x)
    grid_y = grid_y if torch.is_tensor(grid_y) else torch.as_tensor(grid_y)
    # Callers keep the predictions wherever their model produced them; align everything
    # on the grid device so a CPU prediction tensor can be scored against a GPU grid.
    dev = grid_x.device
    pred_t = (pred if torch.is_tensor(pred) else torch.as_tensor(np.asarray(pred))).to(dev)
    target_t = (target if torch.is_tensor(target) else torch.as_tensor(np.asarray(target))).to(dev)

    center_err = torch.norm(pred_t[:, 0:2] - target_t[:, 0:2], dim=1)
    axis_err = (pred_t[:, 2:4] - target_t[:, 2:4]).abs().mean(dim=1)
    theta_p = torch.atan2(pred_t[:, 4], pred_t[:, 5])
    theta_t = torch.atan2(target_t[:, 4], target_t[:, 5])
    angle = torch.remainder(theta_p - theta_t + 0.5 * math.pi, math.pi) - 0.5 * math.pi
    angle_deg = torch.rad2deg(angle.abs())

    inter = torch.zeros(n, dtype=torch.float64)
    union = torch.zeros(n, dtype=torch.float64)
    collided = np.zeros(n, dtype=bool)
    safe = np.zeros(n, dtype=bool)
    for lo in range(0, n, chunk):
        hi = min(lo + chunk, n)
        with torch.no_grad():
            pm = render_soft_ellipse_mask(pred_t[lo:hi], grid_x, grid_y, size=patch_size,
                                          temperature=temperature) > 0.5
            tm = render_soft_ellipse_mask(target_t[lo:hi], grid_x, grid_y, size=patch_size,
                                          temperature=temperature) > 0.5
            inter[lo:hi] = (pm & tm).float().sum(dim=(1, 2)).double().cpu()
            union[lo:hi] = (pm | tm).float().sum(dim=(1, 2)).double().cpu()

        occ_c = _occ_chunk(occ, lo, hi)
        pred_c = _to_numpy(pred_t[lo:hi])
        centers = float(patch_size) * 0.5 + pred_c[:, 0:2]
        flags, _worst = ellipse_collision_flags(centers, pred_c[:, 2], pred_c[:, 3],
                                                np.arctan2(pred_c[:, 4], pred_c[:, 5]), occ_c)
        collided[lo:hi] = flags
        safe[lo:hi] = ellipse_center_safe_flags(centers, occ_c)

    iou = (inter + 1e-6) / (union + 1e-6)
    reachable = center_reachable_px(float(patch_size) * 0.5 + _to_numpy(target_t[:, 0:2]), dirs=dirs)
    return {
        "center_error_px": float(center_err.mean()),
        "center_reachable_px": float(np.mean(reachable)),
        "axis_error_px": float(axis_err.mean()),
        "angle_error_deg": float(angle_deg.mean()),
        "iou_percent": float(iou.mean()) * 100.0,
        "collision_rate": float(collided.mean()) * 100.0,
        "center_safe_rate": float(safe.mean()) * 100.0,
    }
