"""Inference helpers for the ray-initialised ellipse model (contract sections 5 and 7).

Mirrors runtime.py: a cached loader plus a batch entry point that returns the same
(A, b, P, c) half-space tuple, so callers can swap the module without changing their
code. runtime.py itself is untouched.

Decoding defaults to argmax(pi) over the R candidate centres, matching config
decode.default = "argmax_pi". The contract 5.1 safety filter is still available: pass
safety_filter=True (or set decode.default to "safe_filter") to test every candidate with
the exact quadratic-form criterion (metrics.ellipse_collision_flags) and keep the
collision-free candidate with the largest pi, falling back to argmax(pi) with
feasible=False when all R candidates collide. The pipeline before that is the one the
trainer uses: occupancy -> cast_rays ranges -> ray feature map -> RayEllipseNet ->
candidate centres.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

from .geometry import extract_boundary_points_batch, parse_neural_iris_outputs
from .geometry import extract_obstacle_boundary_points, parse_neural_iris_output
from .geometry import ray_feature_map
from .metrics import ellipse_collision_flags, make_grid
from .model import RayEllipseNet, out_to_vector
from .rays import cast_rays, cast_rays_batch
from .safe_region import generate_safe_region, generate_safe_regions_batch

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_MODEL_PATH = os.path.join(_PKG_DIR, "models", "ray_ellipse_net_safe.pth")
_CONFIG_PATH = os.path.join(_PKG_DIR, "config.json")

_MODEL = None
_MODEL_DEVICE = None
_MODEL_PATH = None


_CONFIG_CACHE = {}


def load_ray_config():
    """The frozen config, or an empty dict when it is not installed next to the package.

    Cached by (path, mtime, size): every predict/decide call reads it, and re-parsing a
    frozen file on each of them is pure overhead.
    """
    try:
        stat = os.stat(_CONFIG_PATH)
    except OSError:
        return {}
    key = (_CONFIG_PATH, stat.st_mtime_ns, stat.st_size)
    cached = _CONFIG_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except OSError:
        return {}
    _CONFIG_CACHE.clear()
    _CONFIG_CACHE[key] = cfg
    return cfg


def load_ray_model(path=None, device=None):
    """Cached loader -> (model in eval mode, torch.device).

    ray_margin_cells is taken from config.data.ray_margin_cells; it decides d_eff =
    clamp(ranges - margin, 0) and must match the value the features were built with.
    """
    global _MODEL, _MODEL_DEVICE, _MODEL_PATH

    cfg = load_ray_config()
    resolved_path = os.path.abspath(path or _DEFAULT_MODEL_PATH)
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if (_MODEL is not None and _MODEL_PATH == resolved_path
            and _MODEL_DEVICE == str(resolved_device)):
        return _MODEL, resolved_device

    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(f"Ray ellipse model weights not found: {resolved_path}")

    data_cfg = cfg.get("data", {})
    model = RayEllipseNet(num_rays=int(data_cfg.get("num_rays", 32)),
                          patch_size=int(data_cfg.get("patch_size", 128)))
    model.ray_margin_cells = float(data_cfg.get("ray_margin_cells", 1.0))

    try:
        state_dict = torch.load(resolved_path, map_location=resolved_device, weights_only=True)
    except TypeError:
        state_dict = torch.load(resolved_path, map_location=resolved_device)
    model.load_state_dict(state_dict)
    model.to(resolved_device).eval()

    _MODEL = model
    _MODEL_DEVICE = str(resolved_device)
    _MODEL_PATH = resolved_path
    return model, resolved_device


def predict_ray_batch(obs_masks, patch_size=128, model=None, device=None, model_path=None,
                      batch_size=256):
    """Raw model outputs for a stack of 0/1 occupancy masks.

    Returns a dict of numpy arrays keyed center (B,2) absolute cells, cand (B,R,2), a, b,
    theta, sin, cos (B,), pi (B,R), index (B,) of argmax(pi) and vec (B,6) in the
    parse_neural_iris_output layout [dx, dy, a, b, sin, cos] for the argmax centre. The
    ranges come from cast_rays on each map, which is exactly what the sidecar cache holds.
    """
    masks = np.asarray(obs_masks)
    if masks.ndim != 3:
        raise ValueError(f"obs_masks must be (B, H, W), got {masks.shape}")
    if masks.shape[1] != patch_size or masks.shape[2] != patch_size:
        raise ValueError(f"obs_masks must be {patch_size}x{patch_size}, got {masks.shape[1:]}")

    if model is None:
        model, runtime_device = load_ray_model(path=model_path, device=device)
    else:
        runtime_device = next(model.parameters()).device
        model.eval()

    cfg = load_ray_config()
    origin = tuple(float(v) for v in cfg.get("data", {}).get("origin", [patch_size / 2.0] * 2))
    num_rays = int(model.num_rays)
    batch = int(masks.shape[0])
    if batch <= 0:
        return {"center": np.zeros((0, 2)), "cand": np.zeros((0, num_rays, 2)),
                "a": np.zeros(0), "b": np.zeros(0), "theta": np.zeros(0),
                "sin": np.zeros(0), "cos": np.zeros(0), "pi": np.zeros((0, num_rays)),
                "index": np.zeros(0, dtype=np.int64), "vec": np.zeros((0, 6))}

    _, ranges64 = cast_rays_batch(masks, origin=origin, num_rays=num_rays)
    ranges = ranges64.astype(np.float32)
    ranges_t = torch.from_numpy(ranges).to(runtime_device)

    grid_x, grid_y = make_grid(patch_size, device=runtime_device)
    chunks = []
    for lo in range(0, batch, batch_size):
        hi = min(lo + batch_size, batch)
        chunk = np.ascontiguousarray(masks[lo:hi])
        # Move the 0/1 mask as uint8 and widen on the device: the float32 upcast of a
        # 128x128x80 stack is four times the transfer and pure bandwidth.
        occ = torch.from_numpy(chunk).unsqueeze(1).to(runtime_device).float()
        rng = ranges_t[lo:hi]
        n = hi - lo
        dirs = model.ray_dirs.reshape(1, num_rays, 2).expand(n, -1, -1)
        feats = ray_feature_map(dirs, rng, grid_x.expand(n, -1, -1), grid_y.expand(n, -1, -1))
        with torch.no_grad():
            out = model(occ, feats, rng)
            chunks.append({
                "center": out["center"].float().cpu().numpy(),
                "cand": out["cand"].float().cpu().numpy(),
                "a": out["a"].float().cpu().numpy(),
                "b": out["b"].float().cpu().numpy(),
                "theta": out["theta"].float().cpu().numpy(),
                "sin": out["sin"].float().cpu().numpy(),
                "cos": out["cos"].float().cpu().numpy(),
                "pi": out["pi"].float().cpu().numpy(),
                "index": out["index"].cpu().numpy(),
                "vec": out_to_vector(out).float().cpu().numpy(),
            })

    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in chunks[0]}


def default_safety_filter():
    """decode.default decides the default: "safe_filter" enables it, anything else is off."""
    decode_cfg = load_ray_config().get("decode", {}) or {}
    return str(decode_cfg.get("default", "argmax_pi")).strip().lower() in ("safe_filter", "safe")


def select_safe_candidate(cand, a, b, theta, pi, occ):
    """Contract 5.1 for one sample: (index, feasible).

    Every candidate is tested with the exact quadratic-form criterion, the collision-free
    candidate with the largest pi wins, and a fully blocked candidate set falls back to
    argmax(pi) with feasible=False.
    """
    num_rays = int(cand.shape[0])
    stacked = np.repeat((np.asarray(occ) > 0)[None, ...], num_rays, axis=0)
    flags, _worst = ellipse_collision_flags(cand, np.full(num_rays, float(a)),
                                            np.full(num_rays, float(b)),
                                            np.full(num_rays, float(theta)), stacked)
    safe = ~flags
    if bool(safe.any()):
        return int(np.where(safe, pi, -np.inf).argmax()), True
    return int(np.argmax(pi)), False


def _vec_for_index(cand, index, a, b, theta, patch_size):
    """(6,) [dx, dy, a, b, sin, cos] for one selected candidate."""
    center = np.asarray(cand[index], dtype=np.float64)
    half = float(patch_size) * 0.5
    return np.array([center[0] - half, center[1] - half, float(a), float(b),
                     math.sin(float(theta)), math.cos(float(theta))], dtype=np.float64)


def infer_ray_region_batch_ex(obs_masks, patch_size=128, model=None, device=None,
                              model_path=None, safety_filter=None):
    """Detailed decode result; infer_ray_region_batch keeps the historical 4-tuple.

    safety_filter=None follows config decode.default (argmax_pi today, so the filter is
    off). True enables the contract 5.1 rule, False forces plain argmax(pi).

    Returns a dict with a_list, b_list, p_list, c_list (the half-spaces and the decoded
    ellipse), plus feasible (list[bool], or None entries when the filter is off and no
    collision test was run), index (list[int]), pi (list[ndarray]) and vec (N,6) of the
    selected centres. A and b keep their None-on-degenerate semantics from runtime.py.
    """
    if safety_filter is None:
        safety_filter = default_safety_filter()
    masks = np.asarray(obs_masks, dtype=np.uint8)
    batch = len(masks) if masks.ndim >= 1 else 0
    if masks.ndim != 3 or batch <= 0 or masks.shape[1] != patch_size or masks.shape[2] != patch_size:
        return {"a_list": [None] * batch, "b_list": [None] * batch,
                "p_list": [None] * batch, "c_list": [None] * batch,
                "feasible": [None] * batch, "index": [-1] * batch,
                "pi": [None] * batch, "vec": np.zeros((max(batch, 0), 6))}

    pred = predict_ray_batch(masks, patch_size=patch_size, model=model, device=device,
                             model_path=model_path)

    rows = np.arange(batch)
    if safety_filter:
        chosen, feasible = [], []
        for i in rows:
            idx, ok = select_safe_candidate(pred["cand"][i], pred["a"][i], pred["b"][i],
                                            pred["theta"][i], pred["pi"][i], masks[i])
            chosen.append(idx)
            feasible.append(bool(ok))
        index = np.asarray(chosen, dtype=np.int64)
    else:
        index = pred["pi"].argmax(axis=1)
        feasible = [None] * batch

    half = float(patch_size) * 0.5
    centre = pred["cand"][rows, index]
    # sin/cos are recomputed from theta in double precision, exactly as
    # _vec_for_index does; the model's float32 sin/cos are individually rounded and
    # would give a slightly non-orthonormal rotation.
    theta = np.asarray(pred["theta"], dtype=np.float64)
    vecs = np.stack([centre[:, 0] - half, centre[:, 1] - half,
                     np.asarray(pred["a"], dtype=np.float64),
                     np.asarray(pred["b"], dtype=np.float64),
                     np.array([math.sin(t) for t in theta], dtype=np.float64),
                     np.array([math.cos(t) for t in theta], dtype=np.float64)], axis=1)

    p_stack, c_stack = parse_neural_iris_outputs(vecs, patch_size=patch_size)
    points, counts = extract_boundary_points_batch(masks)
    a_stack, b_stack, faces = generate_safe_regions_batch(
        points, counts, c_stack, p_stack, patch_size=patch_size)

    a_list = [a_stack[i, :faces[i]] for i in rows]
    b_list = [b_stack[i, :faces[i]] for i in rows]
    return {"a_list": a_list, "b_list": b_list,
            "p_list": list(p_stack), "c_list": list(c_stack),
            "feasible": feasible, "index": [int(i) for i in index],
            "pi": list(np.asarray(pred["pi"], dtype=float)),
            "vec": np.asarray(vecs, dtype=np.float64)}


def infer_ray_region_batch(obs_masks, patch_size=128, model=None, device=None,
                           model_path=None, safety_filter=None):
    """-> (A_list, b_list, P_list, c_list), one entry per input mask.

    Same signature style as runtime.infer_safe_region_batch_halfspaces: A is the (F,2)
    half-space normals, b the (F,) offsets with A x <= b, P the (2,2) quadratic form of
    the decoded ellipse and c its centre. Entries are None when a mask or the safe
    region is degenerate, matching the baseline helper. The decode follows
    config decode.default (argmax(pi)); pass safety_filter=True for the contract 5.1
    filtered decode and use infer_ray_region_batch_ex for the feasible flags.
    """
    ex = infer_ray_region_batch_ex(obs_masks, patch_size=patch_size, model=model,
                                   device=device, model_path=model_path,
                                   safety_filter=safety_filter)
    return ex["a_list"], ex["b_list"], ex["p_list"], ex["c_list"]


def infer_ray_region_halfspaces(obs_mask, patch_size=128, model=None, device=None,
                                model_path=None, safety_filter=None):
    """Single-mask wrapper around infer_ray_region_batch_ex."""
    masks = np.asarray(obs_mask, dtype=np.uint8)
    if masks.ndim != 2:
        return None, None, None, None
    ex = infer_ray_region_batch_ex(masks[np.newaxis, ...], patch_size=patch_size, model=model,
                                   device=device, model_path=model_path,
                                   safety_filter=safety_filter)
    return ex["a_list"][0], ex["b_list"][0], ex["p_list"][0], ex["c_list"][0]
