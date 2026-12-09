"""The two-phase Gauge schedule: unconstrained guidance, then a fixed constraint.

Reverse index `n = 0..99`, diffusion timestep `t = 99 - n`.

* guidance, `n < GUIDANCE_STEPS`: `lambda = +inf`, so the Gauge map is the identity
  and the latent is the physical trajectory; the Polygon-FiLM gate is 0 and the
  frozen base network runs on its own.
* constrained diffusion, `n >= GUIDANCE_STEPS`: `lambda = 1` and the gate is 1.

The constraint is switched on once and then stays fixed, so the Gauge map only
appears as the network input `x_t = F_{P,1}(z_t)` and as the final decode
`X = F_{P,1}(z)`. There is no time-varying lambda and no scale code any more.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

NUM_TIMESTEPS = 100
GUIDANCE_STEPS = 20
CONSTRAINED_LAMBDA = 1.0


def reverse_index(t: int) -> int:
    """n = 99 - t for the 100-step schedule."""
    return (NUM_TIMESTEPS - 1) - int(t)


def is_guidance(n: int) -> bool:
    """True while the constraint is off."""
    return int(n) < GUIDANCE_STEPS


def polygon_gate(n: int) -> float:
    """m_P(n): the binary switch of the Polygon-FiLM modulation."""
    return 0.0 if is_guidance(n) else 1.0


def lambda_of(n: int) -> float:
    """+inf during guidance (identity map), the fixed 1 in the constrained phase."""
    return float("inf") if is_guidance(n) else CONSTRAINED_LAMBDA


def constrained_timesteps() -> np.ndarray:
    """Diffusion timesteps of the constrained phase, the only ones training samples."""
    return np.arange(0, NUM_TIMESTEPS - GUIDANCE_STEPS, dtype=np.int64)


def phase_table() -> Dict[str, float]:
    """A short human-readable summary of the schedule, used by reports."""
    return {
        "num_timesteps": NUM_TIMESTEPS,
        "guidance_steps": GUIDANCE_STEPS,
        "switch_timestep": NUM_TIMESTEPS - GUIDANCE_STEPS,
        "constrained_lambda": CONSTRAINED_LAMBDA,
        "gate_guidance": polygon_gate(0),
        "gate_constrained": polygon_gate(GUIDANCE_STEPS),
    }


def diffusion_schedule(num_train_timesteps: int = NUM_TIMESTEPS, device: str = "cpu") -> Dict[str, np.ndarray]:
    """Squared-cosine schedule, taken from DiPPeR when importable.

    Returns numpy arrays `betas` and `alphas_cumprod`.
    """
    try:
        import sys
        from pathlib import Path

        for parent in Path(__file__).resolve().parents:
            candidate = parent / "third_party" / "dipper" / "src"
            if candidate.is_dir():
                if str(candidate) not in sys.path:
                    sys.path.insert(0, str(candidate))
                break
        from dipper.schedule import DDPMSchedule  # type: ignore

        schedule = DDPMSchedule.squaredcos_cap_v2(num_train_timesteps=int(num_train_timesteps))
        return {
            "betas": np.asarray(schedule.betas, dtype=np.float64),
            "alphas_cumprod": np.asarray(schedule.alphas_cumprod, dtype=np.float64),
        }
    except Exception:
        pass

    s = 0.008
    steps = np.arange(num_train_timesteps + 1, dtype=np.float64) / num_train_timesteps
    f = np.cos((steps + s) / (1.0 + s) * np.pi / 2.0) ** 2
    alpha_bar = (f / f[0])[1:]
    betas = 1.0 - alpha_bar / np.concatenate([[1.0], alpha_bar[:-1]])
    return {
        "betas": np.clip(betas, 0.0, 0.999),
        "alphas_cumprod": np.clip(alpha_bar, 0.0, 1.0),
    }
