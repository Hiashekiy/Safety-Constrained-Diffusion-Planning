"""The lambda(n) / m_P(n) schedule and the Gauge scale code.

Reverse index `n = 0..99`, diffusion timestep `t = 99 - n`.
Phases: guidance `n < 10` (lambda = inf, gate 0), contraction `10 <= n < 90`,
refinement `n >= 90` (lambda = 1, gate 1).

The applied lambda is tied to the gate that scales the Polygon-FiLM modulation,
so the Gauge map and the branch that has to compensate for it switch on
together: see `lambda_of`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

NUM_TIMESTEPS = 100
GUIDANCE_STEPS = 10
CONTRACTION_END = 90
CONTRACTION_SPAN = CONTRACTION_END - GUIDANCE_STEPS - 1   # 79, maps n=10..89 to u in [0, 1]


def smoothstep(u: float) -> float:
    """S(u) = 6u^5 - 15u^4 + 10u^3, clipped to [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    return float(6.0 * u**5 - 15.0 * u**4 + 10.0 * u**3)


def polygon_gate(n: int) -> float:
    """m_P(n): the single gate of both the FiLM modulation and the Gauge schedule."""
    n = int(n)
    if n < GUIDANCE_STEPS:
        return 0.0
    if n >= CONTRACTION_END:
        return 1.0
    return smoothstep((n - GUIDANCE_STEPS) / CONTRACTION_SPAN)


def lambda_of(n: int, lambda_max: float) -> float:
    """lambda(n) = lambda_max ** (1 - m_P(n)) / m_P(n); +inf while m_P(n) = 0.

    `forward_map` compresses a point by `1 / (1 + g / lambda)`, so the strength of
    the map is `g / lambda`. Dividing the V7 target `lambda_max ** (1 - m_P)` by the
    same gate `m_P` that scales the Polygon-FiLM modulation keeps the map exactly
    as strong as the branch that has to compensate for it:

    * `m_P = 0` (guidance and `n = 10`) -> lambda = +inf, the map is the identity
      and the branch is off, so no coordinate is distorted behind the network's back;
    * `m_P = 1` (`n >= 90`) -> lambda = 1, the design value of the refinement phase;
    * in between the compression `g / lambda = g * m_P / lambda_max ** (1 - m_P)`
      grows with the gate and never exceeds it for `g <= 1`.

    Training (`build_gauge_step`) and inference read this one function, so the
    network input distribution stays the same on both sides.
    """
    n = int(n)
    gate = polygon_gate(n)
    if gate <= 0.0:
        return float("inf")
    return float(lambda_max) ** (1.0 - gate) / gate


def lambda_array(lambda_max: float) -> np.ndarray:
    return np.array([lambda_of(n, lambda_max) for n in range(NUM_TIMESTEPS)], dtype=np.float64)


def gauge_scale_code(n: int, lambda_max: float) -> Tuple[float, float]:
    """r_lambda = [log(lambda(n)) / log(lambda_max), a_lambda].

    `a_lambda` is 0 whenever lambda is +inf, so the scale branch is inactive while
    the Gauge map is the identity. `ell` is the log ratio of the applied lambda and
    exceeds 1 in the early contraction, where the map is still almost the identity.
    """
    n = int(n)
    lam = lambda_of(n, lambda_max)
    if not np.isfinite(lam):
        return 0.0, 0.0
    ell = float(np.log(lam) / np.log(lambda_max)) if lambda_max > 1.0 else 0.0
    return ell, 1.0


def calibrate_lambda_max(gauge_values: np.ndarray, quantile: float = 0.99,
                         relative_shrink: float = 0.01) -> float:
    """lambda_max >= Q_quantile(g) / relative_shrink.

    A point with g = G is pulled to a relative shrink rho = g / (lambda + g); with
    the default 1 % target and the 99th percentile point this gives 99 * G_0.99.
    """
    values = np.abs(np.asarray(gauge_values, dtype=np.float64)).ravel()
    if values.size == 0:
        raise ValueError("cannot calibrate lambda_max from an empty array")
    g_high = float(np.quantile(values, quantile))
    if g_high <= 0.0:
        return 1.0
    return float(max(g_high / relative_shrink, 1.0 + 1e-6))


def diffusion_schedule(num_train_timesteps: int = NUM_TIMESTEPS, device: str = "cpu") -> Dict[str, np.ndarray]:
    """Squared-cosine schedule, taken from DiPPeR when importable.

    Returns numpy arrays `betas` and `alphas_cumprod` of length
    `num_train_timesteps`.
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


def phase_table(lambda_max: float) -> Dict[str, Optional[float]]:
    """A short human-readable summary of the schedule, used by reports."""
    lam = lambda_array(lambda_max)
    return {
        "lambda_max": float(lambda_max),
        "lambda_n10": float(lam[GUIDANCE_STEPS]),      # +inf: the gate is still 0
        "lambda_n50": float(lam[50]),
        "lambda_n89": float(lam[CONTRACTION_END - 1]),
        "lambda_n99": float(lam[-1]),
        "gate_n10": polygon_gate(10),
        "gate_n50": polygon_gate(50),
        "gate_n89": polygon_gate(89),
    }
