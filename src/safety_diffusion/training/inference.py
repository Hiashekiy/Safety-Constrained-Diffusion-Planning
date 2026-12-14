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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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


class _GraphRunner:
    """Replays one captured policy call under a CUDA graph.

    A step of this model costs about 5 ms and only 2.5 ms of that is GPU work; the
    rest is launch overhead of a few hundred small kernels. Capturing the call once
    and replaying it with new inputs collapses that overhead, measured 5.2 -> 2.8 ms
    per call with bit-identical output. The capture is valid per sample because the
    map conditioning, the polygon token and the gate never change inside one sample.
    """

    def __init__(self, sampler: "GaugeSampler", side: bool, sample: torch.Tensor,
                 timestep: torch.Tensor) -> None:
        self.sampler = sampler
        self.side = bool(side)
        self.static_sample = torch.zeros_like(sample)
        self.static_time = torch.zeros_like(timestep)
        self.static_sample.copy_(sample)
        self.static_time.copy_(timestep)
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(3):
                self._invoke()
        torch.cuda.current_stream().wait_stream(warmup)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        capture = torch.cuda.Stream()
        capture.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture):
            with torch.cuda.graph(self.graph):
                self.static_out = self._invoke()
        torch.cuda.current_stream().wait_stream(capture)

    def _invoke(self) -> torch.Tensor:
        return self.sampler._call_policy(self.static_sample, self.static_time, self.side)

    def run(self, sample: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        self.static_sample.copy_(sample)
        self.static_time.copy_(timestep)
        self.graph.replay()
        return self.static_out


class GaugeSampler:
    """Runs the 100-step reverse process of the Gauge-conditioned policy."""

    def __init__(self, policy, alphas_cumprod: Optional[np.ndarray] = None,
                 betas: Optional[np.ndarray] = None,
                 num_timesteps: int = NUM_TIMESTEPS, device: str = "cpu",
                 clip_latent: Optional[float] = None,
                 on_inverse_failure: str = "raise",
                 constrained_noise_scale: float = CONSTRAINED_NOISE_SCALE,
                 constrained_steps: Optional[int] = None,
                 guidance_steps: Optional[int] = None,
                 use_cuda_graph: bool = False,
                 graph_min_steps: int = 40,
                 constrained_timesteps: Optional[Sequence[int]] = None,
                 side_branch: bool = True,
                 switch_noise_scale: float = 1.0,
                 constrained_noise_schedule: str = "constant"):
        if float(constrained_noise_scale) < 0.0:
            raise ValueError(
                f"constrained_noise_scale must be non-negative, got {constrained_noise_scale}"
            )
        if float(switch_noise_scale) < 0.0:
            raise ValueError(
                f"switch_noise_scale must be non-negative, got {switch_noise_scale}"
            )
        if constrained_noise_schedule not in ("constant", "ramp_up", "ramp_down"):
            raise ValueError(
                f"unknown constrained_noise_schedule: {constrained_noise_schedule!r}"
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
        # Ablation switch: 0 removes the re-noising draw that carries the clean
        # estimate into the constrained phase, leaving only the schedule-scaled
        # mean; 1 keeps the original behaviour.
        self.switch_noise_scale = float(switch_noise_scale)
        # Ablation knob: how the constrained-phase posterior noise is spread over
        # its steps. "constant" applies constrained_noise_scale everywhere,
        # "ramp_up" grows it linearly from 0 to the scale, "ramp_down" tapers it.
        self.constrained_noise_schedule = str(constrained_noise_schedule)
        # Ablation switch: with side_branch=False the constrained phase still runs
        # inside the Gauge maps (forward map, latent units, endpoints, decode) but
        # the polygon token never reaches the network, i.e. the gate stays 0 as in
        # the guidance phase.
        self.side_branch = bool(side_branch)
        self._polygon_features: Optional[torch.Tensor] = None
        self.use_cuda_graph = bool(use_cuda_graph)
        self.graph_min_steps = int(graph_min_steps)
        self._obs_cond: Optional[torch.Tensor] = None
        self._graphs: Dict[bool, _GraphRunner] = {}
        self._gate: Optional[torch.Tensor] = None
        self.timesteps = self._timestep_plan(guidance_steps, constrained_steps)
        if constrained_timesteps is not None:
            custom = list(constrained_timesteps)
            switch = self.num_timesteps - GUIDANCE_STEPS
            if (not 2 <= len(custom) <= switch
                    or any(not isinstance(t, (int, np.integer)) for t in custom)
                    or custom[0] != switch - 1 or custom[-1] != 0
                    or any(a <= b for a, b in zip(custom, custom[1:]))):
                raise ValueError(f"constrained_timesteps must strictly descend from {switch - 1} to 0")
            if constrained_steps is not None and len(custom) != constrained_steps:
                raise ValueError("constrained_steps must match the explicit constrained timetable")
            self.timesteps = [t for t in self.timesteps if t >= switch] + [int(t) for t in custom]
        self.constrained_steps = sum(1 for t in self.timesteps
                                     if t < self.num_timesteps - GUIDANCE_STEPS)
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
    @staticmethod
    def _subsample(high: int, low: int, count: Optional[int], power: float = 2.0) -> List[int]:
        """`count` timesteps from high down to low, both ends included.

        The spacing is denser at the high-noise end (`power` = 2), where the
        clean estimate is roughest and an extra step pays the most.
        """
        total = high - low
        if total <= 0:
            return [high]
        if count is None or count >= total + 1:
            return list(range(high, low - 1, -1))
        count = int(count)
        if count < 2:
            raise ValueError(
                f"a step count must be at least 2 to span {high}..{low}, got {count}"
            )
        picks: List[int] = []
        for index in range(count):
            share = (index / (count - 1)) ** power
            timestep = int(round(high - share * total))
            if timestep not in picks:
                picks.append(timestep)
        for timestep in range(low, high + 1):
            if len(picks) >= count:
                break
            if timestep not in picks:
                picks.append(timestep)
        return sorted(picks, reverse=True)[:count]

    def _timestep_plan(self, guidance_steps: Optional[int],
                       constrained_steps: Optional[int]) -> List[int]:
        """Timesteps to visit, descending: the guidance block down to the switch,
        then the constrained block down to 0. Either block can be subsampled.

        A subsampled block cannot use the DDPM posterior (it needs consecutive
        timesteps), so those steps are taken with the deterministic DDIM update.
        """
        switch = self.num_timesteps - GUIDANCE_STEPS
        for name, count, limit in (("guidance_steps", guidance_steps, GUIDANCE_STEPS),
                                   ("constrained_steps", constrained_steps,
                                    self.num_timesteps - GUIDANCE_STEPS)):
            if count is not None and not 2 <= int(count) <= limit:
                raise ValueError(f"{name} must be between 2 and {limit}, got {count}")
        guidance = self._subsample(self.num_timesteps - 1, switch, guidance_steps)
        constrained = self._subsample(switch - 1, 0, constrained_steps)
        if guidance[-1] != switch:
            raise ValueError("the guidance block must end on the switch timestep")
        return guidance + constrained
        total = self.num_timesteps - GUIDANCE_STEPS
        if constrained_steps is not None:
            constrained_steps = int(constrained_steps)
            if not 1 <= constrained_steps <= total:
                raise ValueError(
                    f"constrained_steps must be between 1 and {total}, got {constrained_steps}"
                )
        guidance = list(range(self.num_timesteps - 1, total - 1, -1))
        if constrained_steps is None or constrained_steps >= total:
            constrained = list(range(total - 1, -1, -1))
        else:
            # Denser at high t: the clean estimate is roughest right after the
            # switch (crease 0.56 m at t=79 down to 0.011 m at t=0), so the
            # early steps pay. Measured on 150:3 with 40 steps, this shape
            # gives ADE 0.092 m / crease 0.051 m against 0.137 / 0.137 uniform.
            picks: List[int] = []
            span = total - 1
            for index in range(constrained_steps):
                share = (index / (constrained_steps - 1)) ** 2.0 if constrained_steps > 1 else 0.0
                timestep = int(round(span - share * span))
                if timestep not in picks:
                    picks.append(timestep)
            # rounding collapses neighbours at the dense end, so top the list
            # up from the largest timesteps that are still free
            for timestep in range(span, -1, -1):
                if len(picks) >= constrained_steps:
                    break
                if timestep not in picks:
                    picks.append(timestep)
            constrained = sorted(picks, reverse=True)
        return guidance + constrained

    def _alpha(self, t: int) -> float:
        return float(self.alphas_cumprod[int(t)])

    def _policy_noise(self, sample: torch.Tensor, t: int, obs_cond: torch.Tensor,
                      regions: Optional[Tuple[torch.Tensor, ...]],
                      gate: float, side: bool) -> torch.Tensor:
        """Predict noise; `side=False` bypasses the Polygon-FiLM branch entirely."""
        timestep = torch.full((sample.shape[0],), int(t), dtype=torch.long, device=sample.device)
        if not side:
            if self._can_graph(sample):
                return self._graph_call(False, sample, timestep)
            with torch.no_grad():
                return self.policy(sample=sample, timestep=timestep, obs_cond=obs_cond, side=False)
        if regions is None:
            raise ValueError("the Gauge branch needs regions; none were provided")
        # The regions never change inside one sample, so the polygon token is
        # computed once instead of on every constrained step: the encoder plus the
        # extra kernels it launches cost 1.8 of the 7.5 ms a constrained step needs.
        if self._polygon_features is None:
            A, bias, centre, mask = regions
            with torch.no_grad():
                self._polygon_features = self.policy.region_features(A, bias, centre, mask)
        if self._can_graph(sample):
            return self._graph_call(True, sample, timestep)
        with torch.no_grad():
            return self.policy(
                sample=sample, timestep=timestep, obs_cond=obs_cond,
                polygon_features=self._polygon_features,
                polygon_gate=self._gate_tensor(sample.device),
            )

    def _gate_tensor(self, device: torch.device) -> torch.Tensor:
        """A ready-made gate tensor.

        Creating it inside a captured region would copy a host scalar to the
        device, which CUDA forbids while a stream is capturing."""
        if self._gate is None or self._gate.device != torch.device(device):
            self._gate = torch.ones(1, dtype=torch.float32, device=device)
        return self._gate

    def _can_graph(self, sample: torch.Tensor) -> bool:
        """Capture pays only on long runs: it costs about 45 ms per phase."""
        return (self.use_cuda_graph and isinstance(sample, torch.Tensor)
                and sample.is_cuda and sample.shape[0] == 1
                and len(self.timesteps) >= self.graph_min_steps)

    def _call_policy(self, sample: torch.Tensor, timestep: torch.Tensor, side: bool) -> torch.Tensor:
        """One policy call with the sample-level constants already fixed.

        This is what a CUDA graph captures: everything that changes between steps
        arrives through `sample` and `timestep`, everything else is constant for
        the whole sample (the map conditioning, the polygon token, the gate).
        """
        with torch.no_grad():
            if not side:
                return self.policy(sample=sample, timestep=timestep, obs_cond=self._obs_cond,
                                   side=False)
            return self.policy(sample=sample, timestep=timestep, obs_cond=self._obs_cond,
                               polygon_features=self._polygon_features,
                               polygon_gate=self._gate_tensor(sample.device))

    def _graph_call(self, side: bool, sample: torch.Tensor, timestep: torch.Tensor):
        runner = self._graphs.get(side)
        if runner is None:
            runner = _GraphRunner(self, side, sample, timestep)
            self._graphs[side] = runner
        return runner.run(sample, timestep)

    def _x0_from_eps(self, latent: np.ndarray, eps: np.ndarray, t: int,
                     clip: Optional[float] = None) -> np.ndarray:
        """The clean estimate, optionally clipped the way the original scheduler does."""
        alpha = self._alpha(t)
        x0 = (latent - np.sqrt(1.0 - alpha) * eps) / np.sqrt(alpha)
        if clip is not None:
            x0 = np.clip(x0, -clip, clip)
        return x0

    def _ddim_step(self, latent: np.ndarray, eps: np.ndarray, t: int, t_next: int,
                   clip: Optional[float] = None) -> np.ndarray:
        """Deterministic DDIM update from t to t_next (eta = 0).

        Used only when the constrained phase skips timesteps: the DDPM posterior
        is defined for t -> t - 1 and has no meaning across a gap.
        """
        alpha = self._alpha(t)
        alpha_next = self._alpha(t_next)
        x0 = self._x0_from_eps(latent, eps, t, clip=clip)
        return np.sqrt(alpha_next) * x0 + np.sqrt(1.0 - alpha_next) * eps

    def _constrained_scale(self, index: int, total: int) -> float:
        """Noise scale for the index-th constrained step of a phase of length total."""
        base = self.constrained_noise_scale
        if base <= 0.0 or total <= 0:
            return 0.0
        if self.constrained_noise_schedule == "ramp_up":
            return base * float(index + 1) / float(total)
        if self.constrained_noise_schedule == "ramp_down":
            return base * float(total - index) / float(total)
        return base

    def _ddpm_step(self, latent: np.ndarray, eps: np.ndarray, t: int,
                   rng: np.random.Generator,
                   clip_x0: Optional[float] = None,
                   noise_scale: float = 1.0,
                   noise: Optional[np.ndarray] = None) -> np.ndarray:
        """One DDPM posterior step: z_{t-1} from z_t and the predicted noise.

        At `t = 0` the posterior has no variance and the step returns the clean
        latent estimate itself. `clip_x0` reproduces the original DiPPeR
        `clip_sample`; the constrained phase leaves it unset.

        `noise` replaces the internal draw, so a caller can replay an exact
        realisation (used to check a differentiable rollout against this one).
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
        draw = rng.standard_normal(size=latent.shape) if noise is None else noise
        return mean + noise_scale * np.sqrt(variance) * draw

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
               record_steps: bool = False,
               regions_fixed: Optional[Tuple[np.ndarray, ...]] = None,
               start_from: Optional[int] = None,
               noise_sequence: Optional[Sequence[np.ndarray]] = None) -> Dict[str, Any]:
        """Return the final trajectory, the guide trajectory, the regions and a log.

        `start` and `goal` are the physical endpoints in the unit box and are
        required: they are enforced exactly in the returned trajectory.

        With `side_branch=False` the constrained steps still run inside the Gauge
        maps but the polygon token is never injected, so the gate stays at 0.

        `regions_fixed` supplies the region sequence up front, as the
        `(A, bias, centre, mask)` tuple the provider would have returned, and
        `start_from` then starts the reverse loop at that timestep from Gaussian
        noise. Together they skip the region-free guidance phase and ask a single
        question: can this policy denoise inside a region sequence it was handed,
        when nobody had to build that sequence first?

        `noise_sequence` supplies one standard-normal draw per constrained step
        that would otherwise sample from `rng`, in the same order, so a caller
        can drive this sampler and a differentiable rollout from one realisation.
        """
        if mode not in SAMPLING_MODES:
            raise ValueError(f"unknown sampling mode {mode!r}; expected one of {SAMPLING_MODES}")
        if mode == "gauge" and region_provider is None and regions_fixed is None:
            raise ValueError(
                "mode='gauge' needs a region_provider; use mode='baseline' for the plain "
                "DiPPeR loop without Gauge maps or Polygon-FiLM"
            )
        if region_provider is not None and regions_fixed is not None:
            raise ValueError("give region_provider or regions_fixed, not both")
        if start_from is not None and regions_fixed is None:
            raise ValueError(
                "start_from needs regions_fixed: with no guidance phase there is nothing to "
                "build the regions from"
            )
        if mode == "baseline" and region_provider is not None:
            raise ValueError("mode='baseline' must not receive a region_provider")
        if start is None or goal is None:
            raise ValueError("start and goal are required to enforce the endpoint constraint")

        rng = np.random.default_rng(seed)
        self._polygon_features = None
        self._graphs.clear()
        if obs_cond is None:
            if image is None:
                raise ValueError("provide obs_cond or image/start/goal")
            with torch.no_grad():
                obs_cond = self.policy.encode_obs(image.to(self.device), start.to(self.device),
                                                  goal.to(self.device))
        self._obs_cond = obs_cond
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
        noise_draws = iter(noise_sequence) if noise_sequence is not None else None

        def next_noise(shape: Tuple[int, ...]) -> Optional[np.ndarray]:
            if noise_draws is None:
                return None
            try:
                draw = np.asarray(next(noise_draws), dtype=np.float64)
            except StopIteration as exc:
                raise RuntimeError(
                    "noise_sequence ran out before the constrained phase finished"
                ) from exc
            if draw.shape != shape:
                raise ValueError(f"noise_sequence entry has shape {draw.shape}, expected {shape}")
            return draw

        plan = self.timesteps if start_from is None \
            else [t for t in self.timesteps if t <= int(start_from)]
        if not plan:
            raise ValueError(f"start_from={start_from} leaves no timesteps to run")
        if regions_fixed is not None:
            regions_np = tuple(np.asarray(r, dtype=np.float64) for r in regions_fixed)
            regions_t = tuple(torch.as_tensor(r, dtype=torch.float32, device=self.device)
                              for r in regions_np)
            endpoint_latents = self._prepare_endpoints(
                log, plan[0], (self.num_timesteps - 1) - plan[0],
                start_np, goal_np, regions_np, failed)
            if record_steps:
                x0_hat = self._clamp_physical(z.copy(), start_np, goal_np)
        constrained_total = sum(1 for t in plan if t < switch_t)
        constrained_index = 0
        for position, t in enumerate(plan):
            t_next = plan[position + 1] if position + 1 < len(plan) else None
            skips = t_next is not None and t_next != t - 1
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
                    # x_t is the state entering this step: the noisy sample itself.
                    # The clean estimate alone looks frozen once it has converged,
                    # so a visualiser needs both to show the diffusion happening.
                    trajectory_steps.append({
                        "t": int(t), "n": int(n), "stage": "guidance",
                        "lambda": float("inf"), "gate": 0.0, "x_t": z.copy(),
                        "x0_hat": x0_hat.copy(),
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
                if skips:
                    z = self._ddim_step(z, eps_np, t, t_next, clip=CLIP_SAMPLE_RANGE)
                else:
                    z = self._ddpm_step(z, eps_np, t, rng, clip_x0=CLIP_SAMPLE_RANGE)
                if at_switch:
                    # the guidance phase hands over an almost clean trajectory, but the
                    # reverse step at t - 1 assumes the noise level of the schedule; the
                    # clean estimate is re-noised to that level, otherwise the first
                    # posterior mean divides the clean latent by sqrt(alpha[t - 1]) and
                    # the trajectory blows up before the constrained phase even starts
                    centre_switch = regions_np[2]
                    u0_switch = (x0_hat - centre_switch) / LATENT_NOISE_SCALE
                    alpha_next = self._alpha(t_next if t_next is not None else max(t - 1, 0))
                    switch_noise = 0.0
                    if self.switch_noise_scale > 0.0:
                        switch_noise = (self.switch_noise_scale * np.sqrt(1.0 - alpha_next)
                                        * rng.standard_normal(u0_switch.shape))
                    z = np.sqrt(alpha_next) * u0_switch + switch_noise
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
            gate_value = 1.0 if self.side_branch else 0.0
            eps = self._policy_noise(self._tensor(x_t), t, obs_cond, regions_t, gate_value,
                                     side=self.side_branch)
            eps_np = eps.cpu().numpy().astype(np.float64)
            if record_steps:
                # the clean estimate is decoded only for the record; it never feeds
                # back into the latent, so it is skipped when nobody looks at it
                trajectory_steps.append({
                    "t": int(t), "n": int(n), "stage": "gauge",
                    **({"initial_latent": z.copy()} if t == switch_t - 1 else {}),
                    "lambda": float(CONSTRAINED_LAMBDA), "gate": gate_value,
                    "x_t": x_t.copy(),
                    "x0_hat": self._clamp_physical(
                        forward_map(centre + LATENT_NOISE_SCALE * self._x0_from_eps(z, eps_np, t),
                                    centre, A, bias, CONSTRAINED_LAMBDA, mask),
                        start_np, goal_np),
                })
            entry.update({"stage": "gauge", "lambda": float(CONSTRAINED_LAMBDA),
                          "gate": gate_value})
            if skips:
                # the plan jumped over timesteps, so the posterior has no
                # meaning here; the deterministic DDIM update does, and the
                # optional constrained-phase noise is added at the level of the
                # timestep the update lands on
                z = self._ddim_step(z, eps_np, t, t_next)
                skip_scale = self._constrained_scale(constrained_index, constrained_total)
                if skip_scale > 0.0:
                    alpha_next = self._alpha(t_next) if t_next is not None else 1.0
                    draw = next_noise(z.shape)
                    if draw is None:
                        draw = rng.standard_normal(z.shape)
                    z = z + skip_scale * np.sqrt(max(0.0, 1.0 - alpha_next)) * draw
            else:
                noise_scale = self._constrained_scale(constrained_index, constrained_total)
                draw = next_noise(z.shape) if t > 0 and noise_scale > 0.0 else None
                z = self._ddpm_step(z, eps_np, t, rng, noise_scale=noise_scale, noise=draw)
            constrained_index += 1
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
