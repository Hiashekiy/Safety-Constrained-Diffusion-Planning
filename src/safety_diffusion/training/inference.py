"""Two-phase Gauge sampling: unconstrained guidance, then fixed-constraint diffusion.

Reverse index `n = 99 - t`.

* guidance, `n < GUIDANCE_STEPS`: the plain DiPPeR loop in physical coordinates
  (`lambda = +inf`, the Gauge map is the identity, the Polygon-FiLM branch is off).
  It follows the original DiPPeR scheduler exactly, including the `[-1, 1]` clip of
  the clean estimate. At the last guidance step the clean estimate becomes the guide
  and the regions are built from it.
* constrained diffusion, `n >= GUIDANCE_STEPS`: the latent stays in the Gauge
  latent space and is advanced by the standard DDPM posterior. The Gauge map runs
  once per step to build the network input `x_t = F_{P,1}(z_t)` and once at the end
  to decode `X = F_{P,1}(z)`. Nothing is inverse-mapped or re-noised inside the
  loop.

The latent endpoints are `z_e = F^{-1}_{P,1}(x_e)` through the first and the last
region and are enforced at every constrained step, so the decoded trajectory keeps
the exact physical start and goal.

Two modes are available and they never mix:

* `"gauge"` requires a `region_provider`; from the switch on the Gauge map and the
  Polygon-FiLM branch are active.
* `"baseline"` is the plain DiPPeR loop: no regions, no Gauge map, no FiLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..gauge.mapping import GaugeStats, forward_map, inverse_map
from ..gauge.schedule import (CONSTRAINED_LAMBDA, CONSTRAINED_NOISE_SCALE, GUIDANCE_STEPS,
                              LATENT_NOISE_SCALE, NUM_TIMESTEPS)

TRAJECTORY_LENGTH = 160
SAMPLING_MODES = ("gauge", "baseline")
CLIP_SAMPLE_RANGE = 1.0
"""`DDPMSchedule.clip_sample_range` of the original DiPPeR scheduler.

The guidance phase reproduces the original sampler, so its clean estimate is
clipped to `[-1, 1]` before the posterior mean is formed. The constrained phase
must not clip: its clean label `z_0 = F^{-1}_{P,1}(X_GT)` is not confined to the
unit box, and clipping would distort the Gauge latent distribution.
"""


class InverseMapFailure(RuntimeError):
    """Raised when the inverse Gauge map cannot map a point back to a latent."""

    def __init__(self, message: str, timestep: int, reverse_index: int, lam: float,
                 invalid_indices: List[Any], samples: List[int]):
        super().__init__(message)
        self.timestep = int(timestep)
        self.reverse_index = int(reverse_index)
        self.lam = float(lam)
        self.invalid_indices = list(invalid_indices)
        self.samples = list(samples)


@dataclass
class SamplingLog:
    steps: List[Dict[str, Any]] = field(default_factory=list)
    failures: List[Dict[str, Any]] = field(default_factory=list)

    def record(self, entry: Dict[str, Any]) -> None:
        self.steps.append(entry)

    def record_failure(self, entry: Dict[str, Any]) -> None:
        self.failures.append(entry)

    def summary(self) -> Dict[str, Any]:
        if not self.steps:
            return {}
        latents = [s["latent_abs_max"] for s in self.steps]
        return {
            "steps": len(self.steps),
            "latent_abs_max": float(max(latents)),
            "inverse_failures": len(self.failures),
        }


RegionProvider = Callable[[np.ndarray, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


class GaugeSampler:
    """Runs the 100-step reverse process of the Gauge-conditioned policy."""

    def __init__(self, policy, alphas_cumprod: Optional[np.ndarray] = None,
                 betas: Optional[np.ndarray] = None,
                 num_timesteps: int = NUM_TIMESTEPS, device: str = "cpu",
                 clip_latent: Optional[float] = None,
                 on_inverse_failure: str = "raise",
                 constrained_noise_scale: float = CONSTRAINED_NOISE_SCALE):
        if float(constrained_noise_scale) < 0.0:
            raise ValueError(
                f"constrained_noise_scale must be non-negative, got {constrained_noise_scale}"
            )
        if on_inverse_failure not in ("raise", "mark"):
            raise ValueError(f"unknown on_inverse_failure policy: {on_inverse_failure!r}")
        if int(num_timesteps) != NUM_TIMESTEPS:
            raise ValueError(
                f"the Gauge schedule and its two phases are only defined for "
                f"{NUM_TIMESTEPS} diffusion steps, got {num_timesteps}"
            )
        self.policy = policy
        self.device = device
        self.num_timesteps = int(num_timesteps)
        self.clip_latent = clip_latent
        self.on_inverse_failure = on_inverse_failure
        self.constrained_noise_scale = float(constrained_noise_scale)
        if alphas_cumprod is None:
            from ..gauge.schedule import diffusion_schedule

            alphas_cumprod = diffusion_schedule(self.num_timesteps)["alphas_cumprod"]
        self.alphas_cumprod = np.asarray(alphas_cumprod, dtype=np.float64)
        if len(self.alphas_cumprod) != self.num_timesteps:
            raise ValueError(
                f"alphas_cumprod has {len(self.alphas_cumprod)} entries, expected {self.num_timesteps}"
            )
        if betas is None:
            previous = np.concatenate([[1.0], self.alphas_cumprod[:-1]])
            betas = 1.0 - self.alphas_cumprod / previous
        self.betas = np.asarray(betas, dtype=np.float64)

    # -- helpers -----------------------------------------------------------------
    def _alpha(self, t: int) -> float:
        return float(self.alphas_cumprod[int(t)])

    def _policy_noise(self, sample: torch.Tensor, t: int, obs_cond: torch.Tensor,
                      regions: Optional[Tuple[torch.Tensor, ...]],
                      gate: float, side: bool) -> torch.Tensor:
        """Predict noise; `side=False` bypasses the Polygon-FiLM branch entirely."""
        timestep = torch.full((sample.shape[0],), int(t), dtype=torch.long, device=sample.device)
        with torch.no_grad():
            if not side:
                return self.policy(sample=sample, timestep=timestep, obs_cond=obs_cond, side=False)
            if regions is None:
                raise ValueError("the Gauge branch needs regions; none were provided")
            A, bias, centre, mask = regions
            return self.policy(
                sample=sample, timestep=timestep, obs_cond=obs_cond,
                region_A=A, region_bias=bias, region_centre=centre, region_mask=mask,
                polygon_gate=gate,
            )

    def _x0_from_eps(self, latent: np.ndarray, eps: np.ndarray, t: int,
                     clip: Optional[float] = None) -> np.ndarray:
        """The clean estimate, optionally clipped the way the original scheduler does."""
        alpha = self._alpha(t)
        x0 = (latent - np.sqrt(1.0 - alpha) * eps) / np.sqrt(alpha)
        if clip is not None:
            x0 = np.clip(x0, -clip, clip)
        return x0

    def _ddpm_step(self, latent: np.ndarray, eps: np.ndarray, t: int,
                   rng: np.random.Generator,
                   clip_x0: Optional[float] = None,
                   noise_scale: float = 1.0) -> np.ndarray:
        """One DDPM posterior step: z_{t-1} from z_t and the predicted noise.

        At `t = 0` the posterior has no variance and the step returns the clean
        latent estimate itself. `clip_x0` reproduces the original DiPPeR
        `clip_sample`; the constrained phase leaves it unset.
        """
        beta = float(self.betas[int(t)])
        alpha_t = 1.0 - beta
        alpha_bar = self._alpha(t)
        alpha_bar_prev = self._alpha(t - 1) if t > 0 else 1.0
        x0 = self._x0_from_eps(latent, eps, t, clip=clip_x0)
        mean = (np.sqrt(alpha_bar_prev) * beta / (1.0 - alpha_bar)) * x0             + (np.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)) * latent
        variance = beta * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        if t == 0 or variance <= 0.0 or noise_scale <= 0.0:
            return mean
        return mean + noise_scale * np.sqrt(variance) * rng.standard_normal(size=latent.shape)

    @staticmethod
    def _clamp_physical(array: np.ndarray, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Force the physical endpoints; this is what upstream DiPPeR does each step."""
        array = np.array(array, dtype=np.float64, copy=True)
        array[:, 0, :] = start
        array[:, -1, :] = goal
        return array

    def _endpoint_latents(self, start: np.ndarray, goal: np.ndarray,
                          regions_np: Tuple[np.ndarray, ...]
                          ) -> Tuple[np.ndarray, np.ndarray, GaugeStats, GaugeStats]:
        """z_e = F^{-1}_{P,1}(x_e) through the first and the last region."""
        A, bias, centre, mask = regions_np
        z_start, stats_start = inverse_map(start[:, None, :], centre[:, 0:1], A[:, 0:1],
                                           bias[:, 0:1], CONSTRAINED_LAMBDA, mask[:, 0:1],
                                           strict=False)
        z_goal, stats_goal = inverse_map(goal[:, None, :], centre[:, -1:], A[:, -1:],
                                         bias[:, -1:], CONSTRAINED_LAMBDA, mask[:, -1:],
                                         strict=False)
        return z_start[:, 0], z_goal[:, 0], stats_start, stats_goal

    @staticmethod
    def _failed_samples(stats: GaugeStats) -> List[int]:
        return sorted({int(index[0]) for index in stats.invalid_indices})

    def _prepare_endpoints(self, log: SamplingLog, t: int, n: int,
                           start: np.ndarray, goal: np.ndarray,
                           regions_np: Tuple[np.ndarray, ...],
                           failed: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Inverse-map the physical endpoints once, right after the regions exist.

        The regions never change after the switch, so the endpoint latents are
        computed here and reused by every constrained step; a failure is recorded
        once instead of once per step.
        """
        z_start, z_goal, stats_start, stats_goal = self._endpoint_latents(start, goal, regions_np)
        for stats, where in ((stats_start, "start endpoint"), (stats_goal, "goal endpoint")):
            if not stats.valid:
                for sample_index in self._handle_failure(log, t, n, stats, where):
                    failed[sample_index] = True
        return z_start, z_goal

    def _handle_failure(self, log: SamplingLog, t: int, n: int,
                        stats: GaugeStats, where: str) -> List[int]:
        samples = self._failed_samples(stats)
        log.record_failure({
            "t": int(t), "n": int(n), "lambda": float(CONSTRAINED_LAMBDA), "where": where,
            "invalid_indices": stats.invalid_indices, "samples": samples,
        })
        if self.on_inverse_failure == "raise":
            raise InverseMapFailure(
                f"inverse Gauge map failed at t={t} (n={n}, lambda={CONSTRAINED_LAMBDA:.6g}) for "
                f"samples {samples} at {where}; invalid points {stats.invalid_indices[:8]}",
                timestep=t, reverse_index=n, lam=CONSTRAINED_LAMBDA,
                invalid_indices=stats.invalid_indices, samples=samples,
            )
        return samples

    # -- main loop ---------------------------------------------------------------
    def sample(self, obs_cond: Optional[torch.Tensor] = None, image: Optional[torch.Tensor] = None,
               start: Optional[torch.Tensor] = None, goal: Optional[torch.Tensor] = None,
               region_provider: Optional[RegionProvider] = None,
               initial_noise: Optional[np.ndarray] = None,
               seed: Optional[int] = None,
               length: int = TRAJECTORY_LENGTH,
               mode: str = "gauge",
               record_steps: bool = False) -> Dict[str, Any]:
        """Return the final trajectory, the guide trajectory, the regions and a log.

        `start` and `goal` are the physical endpoints in the unit box and are
        required: they are enforced exactly in the returned trajectory.
        """
        if mode not in SAMPLING_MODES:
            raise ValueError(f"unknown sampling mode {mode!r}; expected one of {SAMPLING_MODES}")
        if mode == "gauge" and region_provider is None:
            raise ValueError(
                "mode='gauge' needs a region_provider; use mode='baseline' for the plain "
                "DiPPeR loop without Gauge maps or Polygon-FiLM"
            )
        if mode == "baseline" and region_provider is not None:
            raise ValueError("mode='baseline' must not receive a region_provider")
        if start is None or goal is None:
            raise ValueError("start and goal are required to enforce the endpoint constraint")

        rng = np.random.default_rng(seed)
        if obs_cond is None:
            if image is None:
                raise ValueError("provide obs_cond or image/start/goal")
            with torch.no_grad():
                obs_cond = self.policy.encode_obs(image.to(self.device), start.to(self.device),
                                                  goal.to(self.device))
        batch = int(obs_cond.shape[0])

        start_np = np.asarray(start, dtype=np.float64).reshape(-1, 2)
        goal_np = np.asarray(goal, dtype=np.float64).reshape(-1, 2)
        if start_np.shape[0] == 1 and batch > 1:
            start_np = np.repeat(start_np, batch, axis=0)
        if goal_np.shape[0] == 1 and batch > 1:
            goal_np = np.repeat(goal_np, batch, axis=0)
        if start_np.shape[0] != batch or goal_np.shape[0] != batch:
            raise ValueError(f"start/goal must have {batch} rows, got {start_np.shape[0]}/{goal_np.shape[0]}")

        z = rng.standard_normal((batch, length, 2)) if initial_noise is None \
            else np.asarray(initial_noise, dtype=np.float64)
        log = SamplingLog()
        regions_t: Optional[Tuple[torch.Tensor, ...]] = None
        regions_np: Optional[Tuple[np.ndarray, ...]] = None
        guide: Optional[np.ndarray] = None
        x0_hat = np.zeros_like(z)
        trajectory_steps: List[Dict[str, Any]] = []
        failed = np.zeros(batch, dtype=bool)
        endpoint_latents: Optional[Tuple[np.ndarray, np.ndarray]] = None
        switch_t = self.num_timesteps - GUIDANCE_STEPS

        for t in range(self.num_timesteps - 1, -1, -1):
            n = (self.num_timesteps - 1) - t
            entry: Dict[str, Any] = {"t": t, "n": n}
            if self.clip_latent is not None:
                z = np.clip(z, -self.clip_latent, self.clip_latent)

            if mode == "baseline" or n < GUIDANCE_STEPS:
                # lambda = inf: the Gauge map is the identity, latent == physical.
                z = self._clamp_physical(z, start_np, goal_np)
                eps = self._policy_noise(self._tensor(z), t, obs_cond, None, 0.0, side=False)
                eps_np = eps.cpu().numpy().astype(np.float64)
                entry["latent_abs_max"] = float(np.abs(z).max())
                at_switch = mode == "gauge" and t == switch_t
                if record_steps or at_switch:
                    x0_hat = self._clamp_physical(
                        self._x0_from_eps(z, eps_np, t, clip=CLIP_SAMPLE_RANGE),
                        start_np, goal_np)
                if record_steps:
                    trajectory_steps.append({
                        "t": int(t), "n": int(n), "stage": "guidance",
                        "lambda": float("inf"), "gate": 0.0, "x0_hat": x0_hat.copy(),
                    })
                if at_switch:
                    guide = x0_hat.copy()
                    regions_np = region_provider(guide, self.device)
                    regions_t = tuple(torch.as_tensor(r, dtype=torch.float32, device=self.device)
                                      for r in regions_np)
                    endpoint_latents = self._prepare_endpoints(
                        log, t, n, start_np, goal_np, regions_np, failed)
                # every step is applied, including the last one: the original DiPPeR
                # loop steps at t = 0 as well and returns that posterior mean
                z = self._ddpm_step(z, eps_np, t, rng, clip_x0=CLIP_SAMPLE_RANGE)
                if at_switch:
                    # the guidance phase hands over an almost clean trajectory, but the
                    # reverse step at t - 1 assumes the noise level of the schedule; the
                    # clean estimate is re-noised to that level, otherwise the first
                    # posterior mean divides the clean latent by sqrt(alpha[t - 1]) and
                    # the trajectory blows up before the constrained phase even starts
                    centre_switch = regions_np[2]
                    u0_switch = (x0_hat - centre_switch) / LATENT_NOISE_SCALE
                    alpha_next = self._alpha(max(t - 1, 0))
                    z = (np.sqrt(alpha_next) * u0_switch
                         + np.sqrt(1.0 - alpha_next) * rng.standard_normal(u0_switch.shape))
                    endpoint_latents = (
                        (endpoint_latents[0] - centre_switch[:, 0]) / LATENT_NOISE_SCALE,
                        (endpoint_latents[1] - centre_switch[:, -1]) / LATENT_NOISE_SCALE,
                    )
                    entry["stage"] = "guide"
                log.record(entry)
                continue

            A, bias, centre, mask = regions_np
            z_start, z_goal = endpoint_latents
            live = ~failed
            z = np.array(z, dtype=np.float64, copy=True)
            z[live, 0, :] = z_start[live]
            z[live, -1, :] = z_goal[live]
            # the guard reads the physical latent so the log stays comparable
            # with the guidance phase
            entry["latent_abs_max"] = float(np.abs(centre + LATENT_NOISE_SCALE * z).max())

            # the Gauge map only builds the network input; the latent itself is
            # advanced by the DDPM posterior, in region-relative units
            x_t = forward_map(centre + LATENT_NOISE_SCALE * z, centre, A, bias,
                              CONSTRAINED_LAMBDA, mask)
            eps = self._policy_noise(self._tensor(x_t), t, obs_cond, regions_t, 1.0, side=True)
            eps_np = eps.cpu().numpy().astype(np.float64)
            if record_steps:
                # the clean estimate is decoded only for the record; it never feeds
                # back into the latent, so it is skipped when nobody looks at it
                trajectory_steps.append({
                    "t": int(t), "n": int(n), "stage": "gauge",
                    "lambda": float(CONSTRAINED_LAMBDA), "gate": 1.0,
                    "x0_hat": self._clamp_physical(
                        forward_map(centre + LATENT_NOISE_SCALE * self._x0_from_eps(z, eps_np, t),
                                    centre, A, bias, CONSTRAINED_LAMBDA, mask),
                        start_np, goal_np),
                })
            entry.update({"stage": "gauge", "lambda": float(CONSTRAINED_LAMBDA), "gate": 1.0})
            z = self._ddpm_step(z, eps_np, t, rng,
                                noise_scale=self.constrained_noise_scale)
            log.record(entry)

        # final decode: the clean latent is mapped into the regions exactly once
        if mode == "gauge" and regions_np is not None:
            A, bias, centre, mask = regions_np
            z_final = np.array(z, dtype=np.float64, copy=True)
            if endpoint_latents is not None:
                live = ~failed
                z_final[live, 0, :] = endpoint_latents[0][live]
                z_final[live, -1, :] = endpoint_latents[1][live]
            trajectory = self._clamp_physical(
                forward_map(centre + LATENT_NOISE_SCALE * z_final, centre, A, bias,
                            CONSTRAINED_LAMBDA, mask),
                start_np, goal_np)
        else:
            trajectory = self._clamp_physical(z, start_np, goal_np)

        if failed.any():
            trajectory[failed] = np.nan

        return {
            "trajectory": trajectory,
            "guide": guide,
            "regions": regions_np,
            "valid": ~failed,
            "failures": log.failures,
            "mode": mode,
            "log": log.summary(),
            "steps": log.steps,
            "trajectory_steps": trajectory_steps,
        }

    # -- conversions -------------------------------------------------------------
    def _tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)
