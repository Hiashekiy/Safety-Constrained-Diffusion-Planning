"""Ellipse geometry shared by both algorithms: template points, sampling, soft masks.

Cell convention, inherited from docs/ray_contract.md section 2: cell (row i, col j) sits
at (x, y) = (j, i), the patch origin is the cell centre (W/2, H/2), and anything outside
the patch counts as occupied. Pixel-centre alignment is always align_corners=False.

Two conventions are frozen here because the checkpoints were trained against them:

* the quadratic form adds AXIS_EPSILON_CELLS inside every 1/axis term, and
* it is built from the network's raw (sin, cos) pair, not from an angle re-derived by
  atan2. The pair is normalised by the model but re-deriving it would round-trip through
  two transcendental functions and break bit parity with the frozen labels.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

AXIS_EPSILON_CELLS = 1e-4
"""Floor added inside every 1/axis term, in cells.

Labels come from an eigen-decomposition of a positive-definite matrix, so a semi-axis can
be arbitrarily close to zero. The floor keeps the quadratic form finite and is part of the
frozen convention: P = R diag(1 / (a + eps), 1 / (b + eps)) R^T with eps = 1e-4.
"""


def unit_ellipse_template(radii, counts, device=None, dtype=torch.float32):
    """Fixed unit-ellipse sample template (K, 2), radii ascending then angle.

    A radius of 0 (or a count of 1) contributes the centre only. This is the same
    construction as PathSafe-Ellipse/ellipsenet/geometry/sampling.py::unit_ellipse_template.
    """
    parts = []
    for radius, count in zip(radii, counts):
        radius, count = float(radius), int(count)
        if radius <= 0.0 or count <= 1:
            parts.append(torch.zeros(1, 2, device=device, dtype=dtype))
            continue
        ang = 2.0 * math.pi * torch.arange(count, device=device, dtype=dtype) / count
        parts.append(torch.stack([radius * torch.cos(ang), radius * torch.sin(ang)], dim=-1))
    return torch.cat(parts, dim=0)


def ellipse_template_points(center, semi_axis_major, semi_axis_minor, angle_rad, template):
    """center (B,R,2), axes (B,), angle (B,), template (K,2) -> points (B,R,K,2).

    The template is scaled by the two semi-axes, rotated by the angle and translated to
    every candidate centre, so one call samples K points on R candidate ellipses.
    """
    c = torch.as_tensor(center)
    dtype, device = c.dtype, c.device
    a = torch.as_tensor(semi_axis_major, dtype=dtype, device=device).reshape(-1, 1)
    b = torch.as_tensor(semi_axis_minor, dtype=dtype, device=device).reshape(-1, 1)
    theta = torch.as_tensor(angle_rad, dtype=dtype, device=device)
    tpl = torch.as_tensor(template, dtype=dtype, device=device).reshape(1, -1, 2)
    B = c.shape[0]
    local = tpl.unsqueeze(1) * torch.stack([a, b], dim=-1).reshape(B, 1, 1, 2)
    ct = torch.cos(theta).reshape(B, 1, 1, 1)
    st = torch.sin(theta).reshape(B, 1, 1, 1)
    lx, ly = local[..., 0:1], local[..., 1:2]
    rotated = torch.cat([ct * lx - st * ly, st * lx + ct * ly], dim=-1)
    return rotated + c.unsqueeze(2)


def ellipse_quadratic(center, semi_axis_major, semi_axis_minor, angle_rad, grid_x, grid_y):
    """centre (B,2), axes (B,), angle (B,), grid (B,H,W) x2 -> rho (B,H,W).

    rho = (rx / a)^2 + (ry / b)^2 in the ellipse frame, so rho < 1 is inside.
    """
    c = torch.as_tensor(center)
    dtype, device = c.dtype, c.device
    gx = torch.as_tensor(grid_x, dtype=dtype, device=device)
    gy = torch.as_tensor(grid_y, dtype=dtype, device=device)
    a = torch.as_tensor(semi_axis_major, dtype=dtype, device=device).reshape(-1, 1, 1) + AXIS_EPSILON_CELLS
    b = torch.as_tensor(semi_axis_minor, dtype=dtype, device=device).reshape(-1, 1, 1) + AXIS_EPSILON_CELLS
    theta = torch.as_tensor(angle_rad, dtype=dtype, device=device).reshape(-1, 1, 1)
    dx = gx - c[:, 0:1, None]
    dy = gy - c[:, 1:2, None]
    rx = dx * torch.cos(theta) + dy * torch.sin(theta)
    ry = -dx * torch.sin(theta) + dy * torch.cos(theta)
    return (rx / a) ** 2 + (ry / b) ** 2


def soft_ellipse_mask(center, semi_axis_major, semi_axis_minor, angle_rad, grid_x, grid_y,
                      temperature):
    """Differentiable ellipse mask (B,H,W): sigmoid(temperature * (1 - rho)).

    Temperature semantics: every temperature puts exactly 0.5 on the boundary (rho = 1)
    and the mask is 1 deep inside and 0 far outside. The temperature sets how sharply it
    crosses, because d(mask)/d(rho) at the boundary equals -temperature/4. So a small
    temperature is a wide, smoothly weighted band and a large temperature approaches the
    hard indicator used when rendering masks for IoU. temperature must be positive; a
    non-positive value returns a constant 0.5 everywhere and is rejected here.
    """
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive, got %r" % (temperature,))
    rho = ellipse_quadratic(center, semi_axis_major, semi_axis_minor, angle_rad, grid_x, grid_y)
    return torch.sigmoid(float(temperature) * (1.0 - rho))


def render_soft_ellipse_mask(vectors, grid_x, grid_y, size=128, temperature=10.0):
    """Soft mask from the (B, 6) vector layout [dx, dy, a, b, sin, cos].

    The centre is (size/2 + dx, size/2 + dy) and the orientation is the raw (sin, cos)
    pair, which is the frozen label convention. Kept as a separate adapter from
    soft_ellipse_mask so that training and metrics call exactly one code path per layout.
    """
    batch_size = vectors.shape[0]

    center_x = (size / 2.0) + vectors[:, 0].view(batch_size, 1, 1)
    center_y = (size / 2.0) + vectors[:, 1].view(batch_size, 1, 1)

    dx = grid_x[:batch_size] - center_x
    dy = grid_y[:batch_size] - center_y

    a_axis = vectors[:, 2].view(batch_size, 1, 1) + AXIS_EPSILON_CELLS
    b_axis = vectors[:, 3].view(batch_size, 1, 1) + AXIS_EPSILON_CELLS
    sin_t = vectors[:, 4].view(batch_size, 1, 1)
    cos_t = vectors[:, 5].view(batch_size, 1, 1)

    rx = dx * cos_t + dy * sin_t
    ry = -dx * sin_t + dy * cos_t

    eq = (rx / a_axis) ** 2 + (ry / b_axis) ** 2
    return torch.sigmoid(float(temperature) * (1.0 - eq))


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


def quadratic_form(center_cells, semi_axis_a_cells, semi_axis_b_cells, sin_angle, cos_angle,
                   precision="float64"):
    """The (2, 2) matrix P with {x : (x - c)^T P (x - c) <= 1} the ellipse.

    P = R diag(1 / (a + eps), 1 / (b + eps)) R^T, R the rotation of the raw (sin, cos)
    pair. Semi-axis a is the first label axis, which the dataset stores as the *minor*
    one, so no ordering is imposed here.

    precision selects the dtype of the whole product. "float32" mirrors the free-centre
    reference exactly (its P is a float32 product of float32 scalars), "float64" mirrors
    the ray-centre reference (whose vector is float64). Keeping the switch explicit is
    what makes Region.halfspaces comparable to the frozen geometry bit for bit: the
    down-stream half-space bias is the normal dotted with obstacle coordinates of order
    128, so a float32-level difference in P grows by two orders of magnitude.
    """
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be 'float32' or 'float64', got %r" % (precision,))
    dtype = np.float32 if precision == "float32" else np.float64
    epsilon = np.asarray(AXIS_EPSILON_CELLS, dtype=dtype)
    a_cells = np.asarray(float(semi_axis_a_cells), dtype=dtype) + epsilon
    b_cells = np.asarray(float(semi_axis_b_cells), dtype=dtype) + epsilon
    r_mat = np.array([
        [float(cos_angle), -float(sin_angle)],
        [float(sin_angle), float(cos_angle)],
    ], dtype=dtype)
    lambda_mat = np.array([
        [np.asarray(1.0, dtype=dtype) / a_cells, np.asarray(0.0, dtype=dtype)],
        [np.asarray(0.0, dtype=dtype), np.asarray(1.0, dtype=dtype) / b_cells],
    ], dtype=dtype)
    # The product accumulates in float64 either way: the reference stored a float32
    # rotation and float32 1/(axis + eps) scalars inside a float64 matrix, because mixing
    # them with the integer zero in the off-diagonal promoted the array. Only the two
    # scalars therefore carry float32 rounding, and they are rounded here the same way.
    return (r_mat.astype(np.float64) @ lambda_mat.astype(np.float64)
            @ r_mat.astype(np.float64).T)


def ellipse_from_vector(vector, patch_size=128, center_precision="float64"):
    """(6,) [dx, dy, a, b, sin, cos] -> (P (2,2), centre (2,) patch cells), float64.

    center_precision reproduces how the reference implementation added the patch centre
    to the network offset, because that one rounding step is amplified downstream: a
    half-ulp shift in the centre rotates the obstacle normals, and the half-space bias is
    the normal dotted with obstacle coordinates of order 128, so the shift grows by two
    orders of magnitude. The free-centre reference adds in float32 (NumPy scalar
    promotion of a float32 offset and a Python float), the ray-centre reference adds in
    float64 (its vector is built as float64). Passing "float32" here keeps
    Region.halfspaces bit-identical to the free-centre reference; "float64" keeps the
    ray-centre one.
    """
    values = np.asarray(vector, dtype=float).reshape(-1)
    if values.size != 6:
        raise ValueError("ellipse vector must have 6 entries, got %d" % values.size)
    half = float(patch_size) * 0.5
    if center_precision == "float32":
        offsets = values.astype(np.float32)
        half_32 = np.float32(half)
        center = np.array([half_32 + offsets[0], half_32 + offsets[1]], dtype=float)
        shape = offsets.astype(float)
    elif center_precision == "float64":
        center = np.array([half + values[0], half + values[1]], dtype=float)
        shape = values
    else:
        raise ValueError("center_precision must be 'float32' or 'float64', got %r"
                         % (center_precision,))
    p_mat = quadratic_form(center, shape[2], shape[3], shape[4], shape[5],
                           precision=center_precision)
    return p_mat, center


def vector_from_ellipse(center_cells, semi_axis_a_cells, semi_axis_b_cells, angle_rad,
                        patch_size=128):
    """Inverse of ellipse_from_vector: patch centre, two axes and an angle -> (6,)."""
    half = float(patch_size) * 0.5
    center = np.asarray(center_cells, dtype=float).reshape(2)
    return np.array([
        center[0] - half,
        center[1] - half,
        float(semi_axis_a_cells),
        float(semi_axis_b_cells),
        math.sin(float(angle_rad)),
        math.cos(float(angle_rad)),
    ], dtype=float)


def ellipse_points(p_mat, center, scale=1.0, num_points=100):
    """(num_points, 2) points on the ellipse boundary described by P, in patch cells.

    The boundary is {(x - c) : (x - c)^T P (x - c) = 1}, so the unit circle has to be
    mapped by the inverse square root P^{-1/2}, not by P^{-1}: the historical helper
    applied P^{-1}, which lands outside the ellipse and satisfies x^T P x = u^T P^{-1} u
    instead of 1. scale multiplies the radius. A singular P yields zeros.
    """
    theta = np.linspace(0, 2 * np.pi, num_points)
    unit_circle = np.array([np.cos(theta), np.sin(theta)])
    p_mat = np.asarray(p_mat, dtype=float)
    try:
        values, vectors = np.linalg.eigh((p_mat + p_mat.T) / 2.0)
        if np.any(values <= 0.0):
            return np.zeros((num_points, 2))
        inverse_root = (vectors * (1.0 / np.sqrt(values))) @ vectors.T
    except np.linalg.LinAlgError:
        return np.zeros((num_points, 2))
    return (float(scale) * inverse_root @ unit_circle).T + np.asarray(
        center, dtype=float).reshape(1, 2)
