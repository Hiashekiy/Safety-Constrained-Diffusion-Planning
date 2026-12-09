"""DDPM schedule of DiPPeR: squaredcos_cap_v2, epsilon prediction, clipped x0.

Upstream used diffusers' DDPMScheduler with num_train_timesteps=100. The schedule
is re-derived here so the reproduction does not depend on a particular diffusers
release, and step() reproduces DDPMScheduler.step() for prediction_type="epsilon".
tests/test_schedule.py compares both implementations when diffusers is installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch


def _cosine_alpha_bar(t: float, s: float = 0.008) -> float:
    return math.cos((t + s) / (1.0 + s) * math.pi / 2.0) ** 2


def betas_for_alpha_bar(num_train_timesteps: int, max_beta: float = 0.999) -> torch.Tensor:
    """diffusers.schedulers.scheduling_ddpm.betas_for_alpha_bar(cosine)."""
    betas = []
    for i in range(num_train_timesteps):
        t1 = i / num_train_timesteps
        t2 = (i + 1) / num_train_timesteps
        betas.append(min(1.0 - _cosine_alpha_bar(t2) / _cosine_alpha_bar(t1), max_beta))
    return torch.tensor(betas, dtype=torch.float32)


@dataclass(frozen=True)
class DDPMSchedule:
    """Inference-time DDPM with the training-time schedule of the released model."""

    betas: torch.Tensor
    alphas_cumprod: torch.Tensor
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    prediction_type: str = "epsilon"

    @classmethod
    def squaredcos_cap_v2(
        cls,
        num_train_timesteps: int = 100,
        clip_sample: bool = True,
        clip_sample_range: float = 1.0,
        prediction_type: str = "epsilon",
    ) -> "DDPMSchedule":
        betas = betas_for_alpha_bar(num_train_timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        return cls(
            betas=betas,
            alphas_cumprod=alphas_cumprod,
            clip_sample=clip_sample,
            clip_sample_range=clip_sample_range,
            prediction_type=prediction_type,
        )

    @property
    def num_train_timesteps(self) -> int:
        return int(self.betas.shape[0])

    def to(self, device) -> "DDPMSchedule":
        return type(self)(
            betas=self.betas.to(device),
            alphas_cumprod=self.alphas_cumprod.to(device),
            clip_sample=self.clip_sample,
            clip_sample_range=self.clip_sample_range,
            prediction_type=self.prediction_type,
        )

    def timesteps(self, num_inference_steps: Optional[int] = None) -> torch.Tensor:
        """Descending training timesteps, matching DDPMScheduler.set_timesteps.

        diffusers walks the schedule in fixed strides of train // n, so a coarse
        run visits 95, 90, ... rather than a linspace from 99. Reproducing that
        keeps every reduced-step run comparable with the upstream code, and makes
        the stride each step actually takes equal to train // n.
        """
        n = self.num_train_timesteps if num_inference_steps is None else int(num_inference_steps)
        if n < 1:
            raise ValueError("num_inference_steps must be >= 1")
        if n > self.num_train_timesteps:
            raise ValueError(
                f"num_inference_steps={n} exceeds num_train_timesteps={self.num_train_timesteps}; "
                "the released model was trained with 100 diffusion steps"
            )
        top = self.num_train_timesteps - 1
        stride = self.num_train_timesteps // n
        idx = [min(i * stride, top) for i in range(n)]
        idx.reverse()
        return torch.tensor(idx, dtype=torch.long)

    def predict_x0(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        timestep: int,
    ) -> torch.Tensor:
        """Estimate the clean x0 from sample x_t and model_output at timestep t."""
        t = int(timestep)
        if not 0 <= t < self.num_train_timesteps:
            raise ValueError(f"timestep {t} outside [0, {self.num_train_timesteps})")
        ac_t = self.alphas_cumprod[t]
        beta_prod_t = 1.0 - ac_t
        if self.prediction_type == "epsilon":
            x0 = (sample - beta_prod_t.sqrt() * model_output) / ac_t.sqrt()
        elif self.prediction_type == "sample":
            x0 = model_output
        elif self.prediction_type == "v_prediction":
            x0 = ac_t.sqrt() * sample - beta_prod_t.sqrt() * model_output
        else:
            raise ValueError(f"unknown prediction_type {self.prediction_type!r}")
        if self.clip_sample:
            x0 = x0.clamp(-self.clip_sample_range, self.clip_sample_range)
        return x0

    def step(
        self,
        model_output: torch.Tensor,
        sample: torch.Tensor,
        timestep: int,
        prev_timestep: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """One ancestral DDPM update, matching diffusers' DDPMScheduler.step.

        The coefficients weight the predicted x0 and the current sample, and the
        effective beta comes from the ratio of the cumulative products, which is how
        diffusers stays exact when beta_t approaches 1 at the top of the schedule.

        prev_timestep must be the next entry of the schedule actually being walked.
        With fewer inference steps than training steps that entry is not t - 1 but
        the coarser stride, and using t - 1 would move the state one training step
        while the network was told a different timestep. Passing -1 means "no
        further step": the update returns the mean with no noise, which is what
        diffusers does for the final step.
        """
        t = int(timestep)
        if not 0 <= t < self.num_train_timesteps:
            raise ValueError(f"timestep {t} outside [0, {self.num_train_timesteps})")
        prev_t = t - 1 if prev_timestep is None else int(prev_timestep)
        if prev_t >= t:
            raise ValueError(f"prev_timestep {prev_t} must be below timestep {t}")
        if prev_t < -1:
            raise ValueError(f"prev_timestep {prev_t} below -1")

        ac_t = self.alphas_cumprod[t]
        ac_prev = self.alphas_cumprod[prev_t] if prev_t >= 0 else torch.ones_like(ac_t)
        beta_prod_t = 1.0 - ac_t
        beta_prod_prev = 1.0 - ac_prev
        current_alpha_t = ac_t / ac_prev
        current_beta_t = 1.0 - current_alpha_t

        x0 = self.predict_x0(model_output, sample, t)

        x0_coef = ac_prev.sqrt() * current_beta_t / beta_prod_t
        sample_coef = current_alpha_t.sqrt() * beta_prod_prev / beta_prod_t
        mean = x0_coef * x0 + sample_coef * sample
        if prev_t < 0:
            return mean
        variance = (beta_prod_prev / beta_prod_t * current_beta_t).clamp(min=1e-20)
        if noise is None:
            noise = torch.randn_like(sample)
        return mean + variance.sqrt() * noise
