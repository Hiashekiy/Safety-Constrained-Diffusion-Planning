"""Gauge-coordinate sampling loop with a guide-then-region switch.

Reverse index `n = 99 - t`. Steps with `t > 90` (`n < 10`) run the plain base
network in physical coordinates; at `t = 90` the predicted clean trajectory
becomes the guide, the 90 stations and 180 regions are built from it, and every
later step switches coordinates `X_t = F(z_t)`, predicts noise, rebuilds
`X_0`, inverse-maps into the next stage's latent and re-noises.

Two modes are available and they never mix:

* `"gauge"` requires a `region_provider`; from `t = 90` on the Gauge map and the
  Polygon-FiLM branch are active.
* `"baseline"` is the plain DiPPeR loop: no regions, no Gauge map, no FiLM.

The start and goal are held exactly in physical coordinates. In the Gauge phase
the latent endpoints are `F^{-1}_{P, lambda}(x_e)` for the first and last region,
never the raw physical endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..gauge.mapping import GaugeStats, forward_map, inverse_map
from ..gauge.schedule import NUM_TIMESTEPS, gauge_scale_code, lambda_of, polygon_gate

TRAJECTORY_LENGTH = 180
GUIDANCE_STEPS = 10
SAMPLING_MODES = ("gauge", "baseline")


class InverseMapFailure(RuntimeError):
    """Raised when the inverse Gauge map cannot map a candidate back to a latent."""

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
        denominators = [s["denominator_min"] for s in self.steps if s.get("denominator_min") is not None]
        amplifications = [s["amplification_max"] for s in self.steps if s.get("amplification_max") is not None]
        return {
            "steps": len(self.steps),
            "latent_abs_max": float(max(latents)),
            "denominator_min": float(min(denominators)) if denominators else None,
            "amplification_max": float(max(amplifications)) if amplifications else None,
            "invalid_points": int(sum(s.get("invalid_points", 0) for s in self.steps)),
            "inverse_failures": len(self.failures),
        }


RegionProvider = Callable[[np.ndarray, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]


class GaugeSampler:
    """Runs the 100-step reverse process of the Gauge-conditioned policy."""

    def __init__(self, policy, lambda_max: float, alphas_cumprod: Optional[np.ndarray] = None,
                 num_timesteps: int = NUM_TIMESTEPS, device: str = "cpu",
                 clip_latent: Optional[float] = None,
                 on_inverse_failure: str = "raise"):
        if on_inverse_failure not in ("raise", "mark"):
            raise ValueError(f"unknown on_inverse_failure policy: {on_inverse_failure!r}")
        if int(num_timesteps) != NUM_TIMESTEPS:
            raise ValueError(
                f"the Gauge schedule and its 10/80/10 phases are only defined for "
                f"{NUM_TIMESTEPS} diffusion steps, got {num_timesteps}"
            )
        self.policy = policy
        self.lambda_max = float(lambda_max)
        self.device = device
        self.num_timesteps = int(num_timesteps)
        self.clip_latent = clip_latent
        self.on_inverse_failure = on_inverse_failure
        if alphas_cumprod is None:
            from ..gauge.schedule import diffusion_schedule

            alphas_cumprod = diffusion_schedule(self.num_timesteps)["alphas_cumprod"]
        self.alphas_cumprod = np.asarray(alphas_cumprod, dtype=np.float64)
        if len(self.alphas_cumprod) != self.num_timesteps:
            raise ValueError(
                f"alphas_cumprod has {len(self.alphas_cumprod)} entries, expected {self.num_timesteps}"
            )

    # -- helpers -----------------------------------------------------------------
    def _alpha(self, t: int) -> float:
        return float(self.alphas_cumprod[int(t)])

    def _policy_noise(self, sample: torch.Tensor, t: int, obs_cond: torch.Tensor,
                      regions: Optional[Tuple[torch.Tensor, ...]],
                      code: np.ndarray, gate: float, side: bool) -> torch.Tensor:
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
                gauge_scale_code=torch.as_tensor(code, dtype=sample.dtype, device=sample.device),
                polygon_gate=gate,
            )

    def _x0_from_eps(self, latent: np.ndarray, eps: np.ndarray, t: int) -> np.ndarray:
        alpha = self._alpha(t)
        return (latent - np.sqrt(1.0 - alpha) * eps) / np.sqrt(alpha)

    def _renoise(self, x0: np.ndarray, t_next: int, rng: np.random.Generator) -> np.ndarray:
        alpha_next = self._alpha(t_next)
        xi = rng.standard_normal(size=x0.shape)
        return np.sqrt(alpha_next) * x0 + np.sqrt(1.0 - alpha_next) * xi

    @staticmethod
    def _clamp_physical(array: np.ndarray, start: np.ndarray, goal: np.ndarray) -> np.ndarray:
        """Force the physical endpoints; this is what upstream DiPPeR does each step."""
        array = np.array(array, dtype=np.float64, copy=True)
        array[:, 0, :] = start
        array[:, -1, :] = goal
        return array

    def _endpoint_latents(self, start: np.ndarray, goal: np.ndarray,
                          regions_np: Tuple[np.ndarray, ...], lam: float
                          ) -> Tuple[np.ndarray, np.ndarray, GaugeStats, GaugeStats]:
        """z_e = F^{-1}_{P, lambda}(x_e) through the first and the last region."""
        A, bias, centre, mask = regions_np
        z_start, stats_start = inverse_map(start[:, None, :], centre[:, 0:1], A[:, 0:1],
                                           bias[:, 0:1], lam, mask[:, 0:1], strict=False)
        z_goal, stats_goal = inverse_map(goal[:, None, :], centre[:, -1:], A[:, -1:],
                                         bias[:, -1:], lam, mask[:, -1:], strict=False)
        return z_start[:, 0], z_goal[:, 0], stats_start, stats_goal

    @staticmethod
    def _failed_samples(stats: GaugeStats) -> List[int]:
        return sorted({int(index[0]) for index in stats.invalid_indices})

    def _handle_failure(self, log: SamplingLog, t: int, n: int, lam: float,
                        stats: GaugeStats, where: str) -> List[int]:
        samples = self._failed_samples(stats)
        log.record_failure({
            "t": int(t), "n": int(n), "lambda": float(lam), "where": where,
            "invalid_indices": stats.invalid_indices, "samples": samples,
        })
        if self.on_inverse_failure == "raise":
            raise InverseMapFailure(
                f"inverse Gauge map failed at t={t} (n={n}, lambda={lam:.6g}) for samples "
                f"{samples} at {where}; invalid points {stats.invalid_indices[:8]}",
                timestep=t, reverse_index=n, lam=lam,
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
        z_last_valid = z.copy()

        for t in range(self.num_timesteps - 1, -1, -1):
            n = (self.num_timesteps - 1) - t
            entry: Dict[str, Any] = {"t": t, "n": n}
            if self.clip_latent is not None:
                z = np.clip(z, -self.clip_latent, self.clip_latent)

            plain = mode == "baseline" or t > self.num_timesteps - 1 - GUIDANCE_STEPS
            if plain:
                # lambda = inf: the Gauge map is the identity, latent == physical.
                z = self._clamp_physical(z, start_np, goal_np)
                eps = self._policy_noise(self._tensor(z), t, obs_cond, None,
                                         np.zeros((batch, 2)), 0.0, side=False)
                eps_np = eps.cpu().numpy().astype(np.float64)
                x0_hat = self._clamp_physical(self._x0_from_eps(z, eps_np, t), start_np, goal_np)
                entry["latent_abs_max"] = float(np.abs(z).max())
                if record_steps:
                    trajectory_steps.append({
                        "t": int(t), "n": int(n), "stage": "guidance",
                        "lambda": float("inf"), "gate": 0.0, "x0_hat": x0_hat.copy(),
                    })
                if mode == "gauge" and t == self.num_timesteps - GUIDANCE_STEPS:
                    guide = x0_hat.copy()
                    regions_np = region_provider(guide, self.device)
                    regions_t = tuple(torch.as_tensor(r, dtype=torch.float32, device=self.device)
                                      for r in regions_np)
                    entry["stage"] = "guide"
                    # The Gauge phase runs in Gauge coordinates, so the physical guide
                    # has to become Z_0 = F^{-1}_{P, lambda}(X_guide) at the lambda of the
                    # first Gauge step (n = GUIDANCE_STEPS) before the next step's noise
                    # is added. `build_gauge_step` does exactly this for the GT; without
                    # it the first Gauge step would treat a physical latent as a Gauge one.
                    # The endpoints are already exact, so their inverse image is the
                    # endpoint latent the Gauge steps recompute anyway.
                    lam_switch = lambda_of(GUIDANCE_STEPS, self.lambda_max)
                    A, bias, centre, mask = regions_np
                    z0_guide, stats = inverse_map(x0_hat, centre, A, bias, lam_switch, mask,
                                                  strict=False)
                    entry["lambda"] = float(lam_switch)
                    entry["denominator_min"] = stats.denominator_min
                    entry["amplification_max"] = stats.amplification_max
                    entry["invalid_points"] = len(stats.invalid_indices)
                    if not stats.valid:
                        for sample_index in self._handle_failure(
                                log, t, n, lam_switch, stats, "guide to gauge latent"):
                            failed[sample_index] = True
                    live = ~failed
                    z = np.where(live[:, None, None], self._renoise(z0_guide, t - 1, rng),
                                 z_last_valid)
                    z_last_valid = z.copy()
                    log.record(entry)
                    continue
                if t == 0:
                    entry["stage"] = "final"
                    log.record(entry)
                    break
                z = self._clamp_physical(self._renoise(x0_hat, t - 1, rng), start_np, goal_np)
                z_last_valid = z.copy()
                log.record(entry)
                continue

            lam = lambda_of(n, self.lambda_max)
            gate = polygon_gate(n)
            code = np.array([gauge_scale_code(n, self.lambda_max)] * batch)
            A, bias, centre, mask = regions_np

            z_start, z_goal, stats_start, stats_goal = self._endpoint_latents(
                start_np, goal_np, regions_np, lam)
            for stats, where in ((stats_start, "start endpoint"), (stats_goal, "goal endpoint")):
                if not stats.valid:
                    for sample_index in self._handle_failure(log, t, n, lam, stats, where):
                        failed[sample_index] = True
            live = ~failed
            z = np.array(z, dtype=np.float64, copy=True)
            z[live, 0, :] = z_start[live]
            z[live, -1, :] = z_goal[live]
            entry["latent_abs_max"] = float(np.abs(z).max())

            x_t = forward_map(z, centre, A, bias, lam, mask)
            eps = self._policy_noise(self._tensor(x_t), t, obs_cond, regions_t, code, gate, side=True)
            eps_np = eps.cpu().numpy().astype(np.float64)
            z0_hat = self._x0_from_eps(z, eps_np, t)
            x0_hat = self._clamp_physical(forward_map(z0_hat, centre, A, bias, lam, mask),
                                          start_np, goal_np)
            if record_steps:
                trajectory_steps.append({
                    "t": int(t), "n": int(n), "stage": "gauge",
                    "lambda": float(lam), "gate": float(gate), "x0_hat": x0_hat.copy(),
                })

            if t == 0:
                entry.update({"stage": "final", "lambda": lam, "gate": gate})
                log.record(entry)
                break

            lam_next = lambda_of(n + 1, self.lambda_max)
            z0_next, stats = inverse_map(x0_hat, centre, A, bias, lam_next, mask, strict=False)
            entry["denominator_min"] = stats.denominator_min
            entry["amplification_max"] = stats.amplification_max
            entry["invalid_points"] = len(stats.invalid_indices)
            if not stats.valid:
                for sample_index in self._handle_failure(log, t, n, lam_next, stats, "trajectory"):
                    failed[sample_index] = True

            # A failed sample never receives unmapped coordinates: it keeps its last
            # valid latent and is reported instead of silently polluting the batch.
            live = ~failed
            z = np.where(live[:, None, None], self._renoise(z0_next, t - 1, rng), z_last_valid)
            if live.any():
                z_start, z_goal, _, _ = self._endpoint_latents(start_np, goal_np, regions_np, lam_next)
                z[live, 0, :] = z_start[live]
                z[live, -1, :] = z_goal[live]
            z_last_valid = z.copy()
            entry.update({"stage": "gauge", "lambda": lam, "gate": gate})
            log.record(entry)

        trajectory = np.array(x0_hat, dtype=np.float64, copy=True)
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
