"""Gauge-coordinate sampling loop with a guide-then-region switch.

Reverse index `n = 99 - t`. Steps with `t > 90` run the plain base network;
at `t = 90` the predicted clean trajectory becomes the guide, the 90 stations
and 180 regions are built from it, and every later step switches coordinates
`X_t = F(z_t)`, predicts noise, rebuilds `X_0`, inverse-maps into the next
stage's latent and re-noises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..gauge.mapping import forward_map, inverse_map
from ..gauge.schedule import NUM_TIMESTEPS, gauge_scale_code, lambda_of, polygon_gate

TRAJECTORY_LENGTH = 180


@dataclass
class SamplingLog:
    steps: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, entry: Dict[str, Any]) -> None:
        self.steps.append(entry)

    def summary(self) -> Dict[str, Any]:
        if not self.steps:
            return {}
        latents = [s["latent_abs_max"] for s in self.steps]
        denominators = [s["denominator_min"] for s in self.steps if s.get("denominator_min") is not None]
        amplifications = [s["amplification_max"] for s in self.steps if s.get("amplification_max") is not None]
        return {
            "steps": len(self.steps),
            "latent_abs_max": float(max(latents)),
            "denominator_min": float(min(denominators)) if denominators else None,
            "amplification_max": float(max(amplifications)) if amplifications else None,
            "invalid_points": int(sum(s.get("invalid_points", 0) for s in self.steps)),
        }


RegionProvider = Callable[[np.ndarray, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


class GaugeSampler:
    """Runs the 100-step reverse process of the Gauge-conditioned policy."""

    def __init__(self, policy, lambda_max: float, alphas_cumprod: Optional[np.ndarray] = None,
                 num_timesteps: int = NUM_TIMESTEPS, device: str = "cpu",
                 clip_latent: Optional[float] = None):
        self.policy = policy
        self.lambda_max = float(lambda_max)
        self.device = device
        self.num_timesteps = int(num_timesteps)
        self.clip_latent = clip_latent
        if alphas_cumprod is None:
            from ..gauge.schedule import diffusion_schedule

            alphas_cumprod = diffusion_schedule(self.num_timesteps)["alphas_cumprod"]
        self.alphas_cumprod = np.asarray(alphas_cumprod, dtype=np.float64)

    # -- helpers -----------------------------------------------------------------
    def _alpha(self, t: int) -> float:
        return float(self.alphas_cumprod[int(t)])

    def _policy_noise(self, sample: torch.Tensor, t: int, obs_cond: torch.Tensor,
                      regions: Optional[Tuple[torch.Tensor, ...]],
                      code: np.ndarray, gate: float) -> torch.Tensor:
        A, bias, centre, mask = regions if regions is not None else self._placeholder_regions(sample)
        with torch.no_grad():
            return self.policy(
                sample=sample, timestep=torch.full((sample.shape[0],), int(t), dtype=torch.long,
                                                   device=sample.device),
                obs_cond=obs_cond,
                region_A=A, region_bias=bias, region_centre=centre, region_mask=mask,
                gauge_scale_code=torch.as_tensor(code, dtype=sample.dtype, device=sample.device),
                polygon_gate=gate,
            )

    def _placeholder_regions(self, sample: torch.Tensor):
        """Zero polygons: used while the gate is still 0."""
        batch, length = sample.shape[0], sample.shape[1]
        A = torch.zeros(batch, length, 1, 2, dtype=sample.dtype, device=sample.device)
        bias = torch.full((batch, length, 1), -1.0, dtype=sample.dtype, device=sample.device)
        centre = torch.zeros(batch, length, 2, dtype=sample.dtype, device=sample.device)
        mask = torch.ones(batch, length, 1, dtype=torch.bool, device=sample.device)
        return A, bias, centre, mask

    def _x0_from_eps(self, latent: np.ndarray, eps: np.ndarray, t: int) -> np.ndarray:
        alpha = self._alpha(t)
        return (latent - np.sqrt(1.0 - alpha) * eps) / np.sqrt(alpha)

    def _renoise(self, x0: np.ndarray, t_next: int, rng: np.random.Generator) -> np.ndarray:
        alpha_next = self._alpha(t_next)
        xi = rng.standard_normal(size=x0.shape)
        return np.sqrt(alpha_next) * x0 + np.sqrt(1.0 - alpha_next) * xi

    # -- main loop ---------------------------------------------------------------
    def sample(self, obs_cond: Optional[torch.Tensor] = None, image: Optional[torch.Tensor] = None,
               start: Optional[torch.Tensor] = None, goal: Optional[torch.Tensor] = None,
               region_provider: Optional[RegionProvider] = None,
               initial_noise: Optional[np.ndarray] = None,
               seed: Optional[int] = None,
               length: int = TRAJECTORY_LENGTH) -> Dict[str, Any]:
        """Return the final trajectory, the guide trajectory, the regions and a log."""
        rng = np.random.default_rng(seed)
        if obs_cond is None:
            if image is None or start is None or goal is None:
                raise ValueError("provide obs_cond or image/start/goal")
            with torch.no_grad():
                obs_cond = self.policy.encode_obs(image.to(self.device), start.to(self.device), goal.to(self.device))
        batch = obs_cond.shape[0]

        z = rng.standard_normal((batch, length, 2)) if initial_noise is None \
            else np.asarray(initial_noise, dtype=np.float64)
        log = SamplingLog()
        regions_t: Optional[Tuple[torch.Tensor, ...]] = None
        regions_np: Optional[Tuple[np.ndarray, ...]] = None
        guide: Optional[np.ndarray] = None
        x0_hat = np.zeros_like(z)

        for t in range(self.num_timesteps - 1, -1, -1):
            n = (self.num_timesteps - 1) - t
            entry: Dict[str, Any] = {"t": t, "n": n, "latent_abs_max": float(np.abs(z).max())}
            if self.clip_latent is not None:
                z = np.clip(z, -self.clip_latent, self.clip_latent)

            if t > self.num_timesteps - 1 - 10:
                eps = self._policy_noise(self._tensor(z), t, obs_cond, None, np.zeros((batch, 2)), 0.0)
                eps_np = eps.cpu().numpy().astype(np.float64)
                x0_hat = self._x0_from_eps(z, eps_np, t)
                if t == self.num_timesteps - 10:
                    guide = x0_hat.copy()
                    if region_provider is not None:
                        regions_np = region_provider(guide, self.device)
                        regions_t = tuple(torch.as_tensor(r, dtype=torch.float32, device=self.device)
                                          for r in regions_np)
                    entry["stage"] = "guide"
                z = self._renoise(x0_hat, t - 1, rng) if t > 0 else x0_hat
                log.record(entry)
                continue

            lam = lambda_of(n, self.lambda_max)
            gate = polygon_gate(n)
            code = np.array([gauge_scale_code(n, self.lambda_max)] * batch)

            x_t = forward_map(z, *self._np_regions(regions_np), lam, self._np_mask(regions_np)) \
                if regions_np is not None else z
            eps = self._policy_noise(self._tensor(x_t), t, obs_cond, regions_t, code, gate)
            eps_np = eps.cpu().numpy().astype(np.float64)
            z0_hat = self._x0_from_eps(z, eps_np, t)

            if regions_np is not None:
                A, bias, centre, mask = regions_np
                x0_hat = forward_map(z0_hat, centre, A, bias, lam, mask)
            else:
                x0_hat = z0_hat

            if t == 0:
                entry.update({"stage": "final", "lambda": lam, "gate": gate})
                log.record(entry)
                break

            lam_next = lambda_of(n + 1, self.lambda_max)
            if regions_np is not None:
                z0_next, stats = inverse_map(x0_hat, centre, A, bias, lam_next, mask, strict=False)
                entry["denominator_min"] = stats.denominator_min
                entry["amplification_max"] = stats.amplification_max
                entry["invalid_points"] = len(stats.invalid_indices)
            else:
                z0_next = x0_hat
            z = self._renoise(z0_next, t - 1, rng)
            entry.update({"stage": "gauge", "lambda": lam, "gate": gate})
            log.record(entry)

        return {
            "trajectory": x0_hat,
            "guide": guide,
            "regions": regions_np,
            "log": log.summary(),
            "steps": log.steps,
        }

    # -- conversions -------------------------------------------------------------
    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    @staticmethod
    def _np_regions(regions_np):
        A, bias, centre, mask = regions_np
        return centre, A, bias

    @staticmethod
    def _np_mask(regions_np):
        return regions_np[3]
