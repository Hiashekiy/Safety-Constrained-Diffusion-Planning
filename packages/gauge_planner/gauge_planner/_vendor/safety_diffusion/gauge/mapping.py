"""The per-region Gauge function and the two maps built on it.

For a convex region `P = {x : A x <= bias}` with unit row normals and centre
`c`, the offsets are `d_j = bias_j - a_j . c > 0` and

    g(v) = max_j a_j . v / d_j,   v = x - c,   g < 1 inside the region.

Both maps act point-wise in the shared actor frame: only the region attached to
that trajectory index differs. Every function accepts either batched arrays
`(B, N, ...)` or a single unbatched sample `(N, ...)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

NEG_INF = -1e18
BATCHED = 3   # centre.ndim for a batched call: (B, N, 2)


def _as_batched(*arrays: Optional[np.ndarray]) -> Tuple[List[Optional[np.ndarray]], bool]:
    """Add a leading batch axis to every array given in unbatched form."""
    out: List[Optional[np.ndarray]] = []
    squeeze = False
    for array in arrays:
        if array is None:
            out.append(None)
            continue
        array = np.asarray(array, dtype=np.float64)
        if array.ndim >= 2 and not squeeze:
            squeeze = True
        out.append(array)
    return out, squeeze


def _batched_call(func, *arrays):
    """Run `func` on batched inputs, accepting unbatched callers."""
    centre = arrays[1]
    if np.asarray(centre).ndim < BATCHED:
        squeezed = [np.asarray(a)[None] if a is not None else None for a in arrays]
        return func(*squeezed)[0] if isinstance(func(*squeezed), np.ndarray) else func(*squeezed)
    return func(*arrays)


def broadcast_lambda(lam, shape: Tuple[int, ...], batched: bool) -> np.ndarray:
    """Expand `lam` onto the shape of a gauge array, rejecting anything else.

    `batched=True` means `shape == (B, N)`, `batched=False` means `(N,)`.

    | lambda        | batched meaning            | unbatched meaning        |
    |---------------|----------------------------|--------------------------|
    | scalar        | shared by all samples/pts  | shared by all points     |
    | `(B,)`       | one per sample             | -                        |
    | `(B, 1)`     | one per sample             | -                        |
    | `(B, N)`     | one per trajectory point   | -                        |
    | `(1,)`       | one per sample             | shared by all points     |
    | `(N,)`       | -                          | one per trajectory point |

    A one-dimensional lambda is always read as one value per sample when the
    call is batched, even if B happens to equal N. Unsupported shapes raise
    instead of being silently reinterpreted.
    """
    lam = np.asarray(lam, dtype=np.float64)
    if not np.all((lam > 0.0) | np.isposinf(lam)):
        raise ValueError(
            f"lambda must be positive or +inf, got {np.asarray(lam, dtype=np.float64).tolist()}"
        )
    if lam.ndim == 0:
        return np.full(shape, float(lam), dtype=np.float64)

    if batched:
        b, n = shape
        if lam.ndim == 1:
            if lam.shape[0] == b:
                return np.repeat(lam[:, None], n, axis=1)
        elif lam.ndim == 2:
            if lam.shape == (b, 1):
                return np.repeat(lam, n, axis=1)
            if lam.shape == (b, n):
                return np.array(lam, dtype=np.float64, copy=True)
        raise ValueError(
            f"cannot broadcast lambda of shape {lam.shape} onto a batched gauge "
            f"array of shape {shape}; expected a scalar, (B,), (B, 1) or (B, N)"
        )

    (n,) = shape
    if lam.ndim == 1 and lam.shape[0] in (1, n):
        if lam.shape[0] == n:
            return np.array(lam, dtype=np.float64, copy=True)
        return np.full(shape, float(lam[0]), dtype=np.float64)
    raise ValueError(
        f"cannot broadcast lambda of shape {lam.shape} onto an unbatched gauge "
        f"array of shape {shape}; expected a scalar, (1,) or (N,)"
    )


def _lambda_batch_axis(lam) -> np.ndarray:
    """Give a 1-D per-point lambda of an unbatched call its leading batch axis."""
    lam = np.asarray(lam, dtype=np.float64)
    return lam[None] if lam.ndim == 1 else lam


def offsets_from_halfspaces(A: np.ndarray, bias: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """d_j = b_j - a_j . c for every halfspace, shape (..., M)."""
    A = np.asarray(A, dtype=np.float64)
    return np.asarray(bias, dtype=np.float64) - np.einsum("...jk,...k->...j", A, np.asarray(centre, dtype=np.float64))


def _gauge_batched(points, centre, A, bias, mask) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)

    d = offsets_from_halfspaces(A, bias, centre)                       # (B, N, M)
    keep = np.ones(d.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    ratio = np.einsum("bnjk,bnk->bnj", A, points - centre) / np.where(keep, d, 1.0)
    ratio = np.where(keep, ratio, NEG_INF)
    return ratio.max(axis=-1)


def gauge_values(points: np.ndarray, centre: np.ndarray, A: np.ndarray, bias: np.ndarray,
                 mask: Optional[np.ndarray] = None) -> np.ndarray:
    """g_i(x_i - c_i) for every point, shape (B, N) or (N,). Inside means g < 1."""
    if np.asarray(centre).ndim < BATCHED:
        return _gauge_batched(points[None], centre[None], A[None], bias[None],
                              None if mask is None else np.asarray(mask)[None])[0]
    return _gauge_batched(points, centre, A, bias, mask)


def _forward_batched(z, centre, A, bias, lam, mask) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64)
    v = z - centre
    g = _gauge_batched(z, centre, A, bias, mask)
    lam = broadcast_lambda(lam, g.shape, batched=True)
    infinite = ~np.isfinite(lam)
    lam_safe = np.where(infinite, 1.0, lam)
    out = centre + v / (1.0 + g / lam_safe)[..., None]
    return np.where(infinite[..., None], z, out)


def forward_map(z: np.ndarray, centre: np.ndarray, A: np.ndarray, bias: np.ndarray,
                lam: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """F_{P, lambda}(z) = c + (z - c) / (1 + g(z - c) / lambda); identity for lambda = inf."""
    if np.asarray(centre).ndim < BATCHED:
        return _forward_batched(z[None], centre[None], A[None], bias[None],
                                _lambda_batch_axis(lam),
                                None if mask is None else np.asarray(mask)[None])[0]
    return _forward_batched(z, centre, A, bias, lam, mask)


@dataclass
class GaugeStats:
    """Diagnostics of an inverse mapping."""

    denominator_min: float = float("inf")
    amplification_max: float = 1.0
    gauge_max: float = 0.0
    valid: bool = True
    invalid_indices: List[Any] = field(default_factory=list)


MAX_AMPLIFICATION = 1.0e3
"""Largest factor the inverse map may stretch a point by before it is rejected.

The inverse map is only defined on the open domain g < lambda and tends to
infinity at the boundary. A denoising iterate that drifts outside the current
domain cannot be mapped back, so those points keep their value and are reported
in GaugeStats instead of being amplified without bound.
"""


def _inverse_batched(x, centre, A, bias, lam, mask, strict: bool,
                     max_amplification: float) -> Tuple[np.ndarray, GaugeStats]:
    x = np.asarray(x, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64)
    v = x - centre
    g = _gauge_batched(x, centre, A, bias, mask)
    lam = broadcast_lambda(lam, g.shape, batched=True)

    infinite = ~np.isfinite(lam)
    lam_safe = np.where(infinite, 1.0, lam)
    denominator = np.where(infinite, 1.0, lam_safe - g)
    with np.errstate(divide="ignore", invalid="ignore"):
        amplification = np.where(infinite, 1.0, lam_safe / denominator)
    # NaN makes every comparison False, so a non-finite input would otherwise be
    # reported as a valid mapping while the output still carries NaN.
    finite = (np.isfinite(x).all(axis=-1) & np.isfinite(g)
              & np.isfinite(denominator) & np.isfinite(amplification))
    bad = ~finite | ((~infinite) & ((denominator <= 0.0) | (amplification > max_amplification)))

    finite_denominator = denominator[~infinite]
    stats = GaugeStats(
        denominator_min=float(finite_denominator.min()) if finite_denominator.size else float("inf"),
        gauge_max=float(np.max(g)),
        valid=not bool(np.any(bad)),
        invalid_indices=np.argwhere(bad).tolist() if np.any(bad) else [],
    )
    if np.any(bad) and strict:
        index = tuple(stats.invalid_indices[0])
        raise FloatingPointError(
            f"inverse map needs g < lambda, got g={float(g[index]):.6f} and lambda={float(lam[index]):.6f} at {index}"
        )

    amplification = np.where(bad, 1.0, amplification)
    out = centre + v * amplification[..., None]
    out = np.where(bad[..., None], x, out)
    stats.amplification_max = float(np.max(amplification))
    return out, stats


def inverse_map(x: np.ndarray, centre: np.ndarray, A: np.ndarray, bias: np.ndarray,
                lam: np.ndarray, mask: Optional[np.ndarray] = None,
                strict: bool = True,
                max_amplification: float = MAX_AMPLIFICATION) -> Tuple[np.ndarray, GaugeStats]:
    """F^{-1}_{P, lambda}(x) = c + lambda / (lambda - g) (x - c), which needs g < lambda.

    With `strict=False` offending points stay in place and are reported in the
    returned statistics instead of raising.
    """
    if np.asarray(centre).ndim < BATCHED:
        out, stats = _inverse_batched(x[None], centre[None], A[None], bias[None],
                                      _lambda_batch_axis(lam),
                                      None if mask is None else np.asarray(mask)[None], strict,
                                      max_amplification)
        return out[0], stats
    return _inverse_batched(x, centre, A, bias, lam, mask, strict, max_amplification)


def gt_margins(gt_points: np.ndarray, centre: np.ndarray, A: np.ndarray, bias: np.ndarray,
               mask: Optional[np.ndarray] = None) -> np.ndarray:
    """delta_i = 1 - g_i(X_GT,i - c_i); must stay positive for every i."""
    return 1.0 - gauge_values(gt_points, centre, A, bias, mask)


def summarise_gauge(values: np.ndarray, quantile: float = 0.99) -> Dict[str, float]:
    values = np.asarray(values, dtype=np.float64).ravel()
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        f"q{int(round(quantile * 100))}": float(np.quantile(values, quantile)),
        "max": float(values.max()),
    }
