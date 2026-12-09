"""One training step of the Gauge latent diffusion objective.

`X_GT` lives in the unit box. For a sampled timestep `t` (reverse index
`n = 99 - t`) the target latent is `Z_0 = F^{-1}_{P, lambda(n)}(X_GT)`, the
network sees `X_t = F_{P, lambda(n)}(Z_t)`, and the only loss is the noise MSE.
The label epsilon is never Gauge-transformed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..gauge.mapping import forward_map, inverse_map
from ..gauge.schedule import NUM_TIMESTEPS, gauge_scale_code, lambda_of, polygon_gate


@dataclass
class GaugeStep:
    """Inputs and labels of one training step, all numpy and batched."""

    sample: np.ndarray              # (B, 180, 2) X_t, network input
    timestep: np.ndarray            # (B,) diffusion timestep
    target: np.ndarray              # (B, 180, 2) epsilon_t
    gauge_scale_code: np.ndarray    # (B, 2)
    polygon_gate: np.ndarray        # (B,)
    lambda_value: np.ndarray        # (B,) inf during guidance
    latent: np.ndarray              # (B, 180, 2) Z_t
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def build_gauge_step(gt: np.ndarray, A: np.ndarray, bias: np.ndarray, centre: np.ndarray,
                     mask: np.ndarray, timestep: np.ndarray, lambda_max: float,
                     alphas_cumprod: np.ndarray, rng: Optional[np.random.Generator] = None,
                     strict: bool = True) -> GaugeStep:
    """Inverse-map the GT, add noise in the latent, forward-map the network input."""
    rng = rng or np.random.default_rng()
    alphas_cumprod = np.asarray(alphas_cumprod, dtype=np.float64)
    if len(alphas_cumprod) != NUM_TIMESTEPS:
        raise ValueError(
            f"the Gauge schedule is only defined for {NUM_TIMESTEPS} diffusion steps, "
            f"got {len(alphas_cumprod)} alphas"
        )
    gt = np.asarray(gt, dtype=np.float64)
    timestep = np.atleast_1d(np.asarray(timestep, dtype=np.int64))
    batch = gt.shape[0]
    if timestep.shape[0] == 1 and batch > 1:
        timestep = np.repeat(timestep, batch)

    reverse = (NUM_TIMESTEPS - 1) - timestep
    lam = np.array([lambda_of(int(n), lambda_max) for n in reverse], dtype=np.float64)
    gate = np.array([polygon_gate(int(n)) for n in reverse], dtype=np.float64)
    code = np.array([gauge_scale_code(int(n), lambda_max) for n in reverse], dtype=np.float64)

    z0, inverse_stats = inverse_map(gt, centre, A, bias, lam, mask, strict=strict)
    alpha = np.asarray(alphas_cumprod, dtype=np.float64)[timestep]
    eps = rng.standard_normal(size=gt.shape)
    z_t = np.sqrt(alpha)[:, None, None] * z0 + np.sqrt(1.0 - alpha)[:, None, None] * eps
    x_t = forward_map(z_t, centre, A, bias, lam, mask)

    diagnostics = {
        "inverse_denominator_min": inverse_stats.denominator_min,
        "inverse_amplification_max": inverse_stats.amplification_max,
        "inverse_valid": inverse_stats.valid,
    }
    return GaugeStep(
        sample=x_t, timestep=timestep, target=eps, gauge_scale_code=code,
        polygon_gate=gate, lambda_value=lam, latent=z_t, diagnostics=diagnostics,
    )


def noise_mse(prediction, target) -> "Any":
    """Mean squared error between predicted and true noise."""
    import torch

    return torch.mean((prediction - target) ** 2)
