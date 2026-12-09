"""One training step of the fixed-constraint Gauge latent diffusion objective.

`X_GT` lives in the unit box. The clean latent label is the fixed
`Z_0 = F^{-1}_{P,1}(X_GT)`, the same for every timestep; the network sees
`X_t = F_{P,1}(Z_t)` with `Z_t = sqrt(alpha_bar_t) Z_0 + sqrt(1 - alpha_bar_t) eps`,
and the only loss is the noise MSE. The label epsilon is never Gauge-transformed.

Only the constrained phase is trained: a timestep whose reverse index is below
`GUIDANCE_STEPS` runs the frozen base network alone, so it is rejected here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ..gauge.mapping import forward_map, inverse_map
from ..gauge.schedule import CONSTRAINED_LAMBDA, GUIDANCE_STEPS, NUM_TIMESTEPS, polygon_gate


@dataclass
class GaugeStep:
    """Inputs and labels of one training step, all numpy and batched."""

    sample: np.ndarray              # (B, 180, 2) X_t, network input
    timestep: np.ndarray            # (B,) diffusion timestep
    target: np.ndarray              # (B, 180, 2) epsilon_t
    polygon_gate: np.ndarray        # (B,) 1 for the whole constrained phase
    latent: np.ndarray              # (B, 180, 2) Z_t
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def build_gauge_step(gt: np.ndarray, A: np.ndarray, bias: np.ndarray, centre: np.ndarray,
                     mask: np.ndarray, timestep: np.ndarray, alphas_cumprod: np.ndarray,
                     rng: Optional[np.random.Generator] = None,
                     strict: bool = True) -> GaugeStep:
    """Inverse-map the GT at the fixed lambda = 1, add noise in the latent, map the input."""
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
    guidance = reverse < GUIDANCE_STEPS
    if np.any(guidance):
        raise ValueError(
            "build_gauge_step only trains the constrained phase; timesteps "
            f"{timestep[guidance].tolist()} have a reverse index below {GUIDANCE_STEPS}"
        )
    gate = np.array([polygon_gate(int(n)) for n in reverse], dtype=np.float64)

    z0, inverse_stats = inverse_map(gt, centre, A, bias, CONSTRAINED_LAMBDA, mask, strict=strict)
    alpha = alphas_cumprod[timestep]
    eps = rng.standard_normal(size=gt.shape)
    z_t = np.sqrt(alpha)[:, None, None] * z0 + np.sqrt(1.0 - alpha)[:, None, None] * eps
    x_t = forward_map(z_t, centre, A, bias, CONSTRAINED_LAMBDA, mask)

    diagnostics = {
        "inverse_denominator_min": inverse_stats.denominator_min,
        "inverse_amplification_max": inverse_stats.amplification_max,
        "inverse_valid": inverse_stats.valid,
        "latent_abs_max": float(np.abs(z0).max()),
    }
    return GaugeStep(
        sample=x_t, timestep=timestep, target=eps, polygon_gate=gate, latent=z_t,
        diagnostics=diagnostics,
    )


def noise_mse(prediction, target) -> "Any":
    """Mean squared error between predicted and true noise."""
    import torch

    return torch.mean((prediction - target) ** 2)
