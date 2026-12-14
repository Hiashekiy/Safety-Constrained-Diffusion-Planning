"""One training step of the fixed-constraint Gauge latent diffusion objective.

`X_GT` lives in the unit box. The clean latent label is the fixed
`Z_0 = F^{-1}_{P,1}(X_GT)`, the same for every timestep. The diffusion runs on the
region-relative latent `U_t = (Z_t - c) / s` with `s = LATENT_NOISE_SCALE`, so
`U_t = sqrt(alpha_bar_t) U_0 + sqrt(1 - alpha_bar_t) eps` and the network sees
`X_t = F_{P,1}(c + s U_t)`. The only loss is the noise MSE, and the label epsilon
is never Gauge-transformed.

Only the constrained phase is trained: a timestep whose reverse index is below
`GUIDANCE_STEPS` runs the frozen base network alone, so it is rejected here.

With `off_label_prob > 0` a fraction of the samples is trained off-label: the
input latent is displaced along a smooth lateral bump, as a wrong guidance-phase
estimate would be, and the epsilon label is recomputed so that the reverse step
still lands on the labelled path inside the regions. Without this the network
only ever sees inputs drawn from the label itself, while at sampling time the
constrained phase starts from the guidance output, which can sit metres away
from it. The displacement is only applied at `t >= off_label_min_timestep`,
because the correction term grows like `sqrt(alpha) / sqrt(1 - alpha)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from ..gauge.mapping import forward_map, inverse_map
from ..gauge.schedule import (CONSTRAINED_LAMBDA, GUIDANCE_STEPS, LATENT_NOISE_SCALE,
                              NUM_TIMESTEPS, polygon_gate)


@dataclass
class GaugeStep:
    """Inputs and labels of one training step, all numpy and batched."""

    sample: np.ndarray              # (B, 160, 2) X_t, network input
    timestep: np.ndarray            # (B,) diffusion timestep
    target: np.ndarray              # (B, 160, 2) epsilon_t
    polygon_gate: np.ndarray        # (B,) 1 for the whole constrained phase
    latent: np.ndarray              # (B, 160, 2) U_t, the region-relative latent
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _smooth_latent_bump(u0: np.ndarray, rng: np.random.Generator,
                        degrees: tuple[float, ...]) -> np.ndarray:
    """Lateral displacement of the latent path, shaped like a wrong guide.

    The bump follows the path normal, vanishes at both endpoints and is smooth
    in between, which is what a guidance-phase estimate looks like. `degrees`
    are the metric amplitudes in metres; they are converted to latent units
    through `1 unit = 5 m` and `s = LATENT_NOISE_SCALE`.
    """
    count, length = u0.shape[0], u0.shape[1]
    frac = np.linspace(0.0, 1.0, length)
    bump = np.zeros_like(u0)
    for i in range(count):
        tangent = np.gradient(u0[i], axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        metres = float(rng.choice(np.asarray(degrees, dtype=np.float64)))
        amplitude = metres / 5.0 / LATENT_NOISE_SCALE
        frequency = rng.uniform(0.4, 1.4)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        profile = amplitude * np.sin(2.0 * np.pi * frequency * frac + phase) * np.sin(np.pi * frac)
        bump[i] = normal * profile[:, None]
    return bump


def build_gauge_step(gt: np.ndarray, A: np.ndarray, bias: np.ndarray, centre: np.ndarray,
                     mask: np.ndarray, timestep: np.ndarray, alphas_cumprod: np.ndarray,
                     rng: Optional[np.random.Generator] = None,
                     strict: bool = True, off_label_prob: float = 0.0,
                     off_label_min_timestep: int = 40,
                     off_label_degrees: tuple[float, ...] = (0.4, 1.2, 2.6)) -> GaugeStep:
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
    u0 = (z0 - centre) / LATENT_NOISE_SCALE
    alpha = alphas_cumprod[timestep]
    eps = rng.standard_normal(size=gt.shape)
    u_t = np.sqrt(alpha)[:, None, None] * u0 + np.sqrt(1.0 - alpha)[:, None, None] * eps
    off_label = np.zeros(batch, dtype=bool)
    if float(off_label_prob) > 0.0:
        eligible = timestep >= int(off_label_min_timestep)
        off_label = eligible & (rng.random(batch) < float(off_label_prob))
        if off_label.any():
            delta = _smooth_latent_bump(u0[off_label], rng, off_label_degrees)
            root_alpha = np.sqrt(alpha[off_label])[:, None, None]
            root_rest = np.sqrt(1.0 - alpha[off_label])[:, None, None]
            u_t[off_label] = u_t[off_label] + root_alpha * delta
            eps[off_label] = eps[off_label] + root_alpha / root_rest * delta
    x_t = forward_map(centre + LATENT_NOISE_SCALE * u_t, centre, A, bias, CONSTRAINED_LAMBDA, mask)

    diagnostics = {
        "inverse_denominator_min": inverse_stats.denominator_min,
        "inverse_amplification_max": inverse_stats.amplification_max,
        "inverse_valid": inverse_stats.valid,
        # the guard reads the physical latent, so an exploded inverse map still shows
        "latent_abs_max": float(np.abs(z0).max()),
        "off_label_fraction": float(off_label.mean()),
    }
    return GaugeStep(
        sample=x_t, timestep=timestep, target=eps, polygon_gate=gate, latent=u_t,
        diagnostics=diagnostics,
    )


@dataclass
class GuidanceStep:
    """Inputs and labels of one guidance-phase training step, all numpy and batched."""

    sample: np.ndarray              # (B, 160, 2) X_t, unwarped unit box
    timestep: np.ndarray            # (B,) diffusion timestep
    target: np.ndarray              # (B, 160, 2) epsilon_t
    polygon_gate: np.ndarray        # (B,) 0 for the whole guidance phase
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def guidance_timesteps() -> np.ndarray:
    """Timesteps whose reverse index is below GUIDANCE_STEPS, i.e. the untrained band."""
    return np.arange(NUM_TIMESTEPS - GUIDANCE_STEPS, NUM_TIMESTEPS, dtype=np.int64)


def build_guidance_step(gt: np.ndarray, timestep: np.ndarray, alphas_cumprod: np.ndarray,
                        rng: Optional[np.random.Generator] = None) -> GuidanceStep:
    """Plain DDPM step on the unwarped trajectory, the band the guidance phase runs.

    The guidance phase calls the base network with `side=False` in physical
    coordinates, so its label is the ordinary epsilon of X_t = sqrt(alpha_bar) X_0
    + sqrt(1 - alpha_bar) eps with X_0 the GT trajectory in the unit box. There is
    no Gauge map and no region input here, and the gate is zero throughout.
    """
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
    constrained = reverse >= GUIDANCE_STEPS
    if np.any(constrained):
        raise ValueError(
            "build_guidance_step only trains the guidance phase; timesteps "
            f"{timestep[constrained].tolist()} belong to the constrained phase"
        )
    alpha = alphas_cumprod[timestep]
    eps = rng.standard_normal(size=gt.shape)
    x_t = np.sqrt(alpha)[:, None, None] * gt + np.sqrt(1.0 - alpha)[:, None, None] * eps
    gate = np.zeros(batch, dtype=np.float64)
    diagnostics = {"latent_abs_max": float(np.abs(x_t).max()),
                   "sqrt_one_minus_alpha_mean": float(np.sqrt(1.0 - alpha).mean())}
    return GuidanceStep(sample=x_t, timestep=timestep, target=eps, polygon_gate=gate,
                        diagnostics=diagnostics)


def noise_mse(prediction, target) -> "Any":
    """Mean squared error between predicted and true noise."""
    import torch

    return torch.mean((prediction - target) ** 2)


def gauge_forward_torch(z, centre, A, bias, mask, lam: float = CONSTRAINED_LAMBDA):
    """Torch mirror of `gauge.mapping.forward_map`, differentiable in `z`.

    `g = max_j a_j . (z - c) / d_j` over the real edges, and
    `F(z) = c + (z - c) / (1 + g / lam)`. The smoothness loss needs the decoded
    trajectory inside the graph, so this repeats the formula instead of calling
    the numpy map.
    """
    import torch

    v = z - centre
    offsets = bias - (A * centre.unsqueeze(2)).sum(dim=-1)
    keep = mask
    safe = torch.where(keep, offsets, torch.ones_like(offsets))
    ratio = (A * v.unsqueeze(2)).sum(dim=-1) / safe
    low = torch.finfo(ratio.dtype).min
    ratio = torch.where(keep, ratio, torch.full_like(ratio, low))
    g = ratio.max(dim=-1).values
    return centre + v / (1.0 + g / lam).unsqueeze(-1)


def trajectory_smoothness(prediction, latent, timestep, centre, A, bias, mask,
                          alphas_cumprod, lam: float = CONSTRAINED_LAMBDA,
                          scale: float = LATENT_NOISE_SCALE, clamp_u: float = 20.0):
    """Mean squared second difference of the decoded clean trajectory.

    The clean latent is read back from the predicted noise,
    `u0_hat = (u_t - sqrt(1 - alpha) eps_hat) / sqrt(alpha)`, decoded with the
    same Gauge map the sampler uses, and differentiated in the actor frame. The
    result is weighted by `alpha = alpha_bar_t`, because at high `t` the clean
    estimate is mostly noise and an unweighted penalty would teach the network to
    shrink its noise prediction instead of smoothing the trajectory.
    """
    import torch

    alpha = torch.as_tensor(np.asarray(alphas_cumprod, dtype=np.float64)[timestep],
                            dtype=latent.dtype, device=latent.device)
    sqrt_alpha = torch.sqrt(alpha).unsqueeze(-1).unsqueeze(-1)
    sqrt_rest = torch.sqrt(torch.clamp(1.0 - alpha, min=1e-12)).unsqueeze(-1).unsqueeze(-1)
    u0 = (latent - sqrt_rest * prediction) / sqrt_alpha
    u0 = torch.clamp(u0, -float(clamp_u), float(clamp_u))
    clean = gauge_forward_torch(centre + scale * u0, centre, A, bias, mask, lam)
    second = clean[:, 2:] - 2.0 * clean[:, 1:-1] + clean[:, :-2]
    per_sample = (second ** 2).sum(dim=-1).mean(dim=-1)
    return (alpha * per_sample).mean()
