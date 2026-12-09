"""Minimal Gauge training entry.

    GaugePolygonSample -> build_gauge_step -> GaugeDiPPERPolicy -> predicted noise
                      -> noise MSE -> backward + optimiser step -> checkpoint

The only loss is the latent noise MSE. The original DiPPeR network is frozen
explicitly here, and the optimiser only ever receives the Gauge side branch
(polygon encoder, Gauge scale encoder, fusion and Polygon-FiLM heads).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.gauge_dataset import GaugePolygonSample, build_gauge_sample
from ..gauge.mapping import gauge_values
from ..gauge.schedule import NUM_TIMESTEPS, calibrate_lambda_max, diffusion_schedule
from ..geometry.regions import RegionValidityError
from ..models.gauge_policy import GaugeDiPPERPolicy
from ..sampling.neural_iris_adapter import NeuralIRISError
from .noise_step import build_gauge_step, noise_mse


@dataclass
class TrainConfig:
    """Everything the training entry needs; no hidden defaults beyond these."""

    checkpoint: str | Path
    output_dir: str | Path
    pairs: Sequence[tuple[int, int]]
    steps: int = 1
    learning_rate: float = 1e-4
    num_timesteps: int = NUM_TIMESTEPS
    device: str = "cpu"
    seed: int = 0
    lambda_max: Optional[float] = None
    lambda_scale: float = 1.0


def collate_samples(samples: Sequence[GaugePolygonSample]) -> Dict[str, np.ndarray]:
    """Stack cached samples into the batched arrays the training step expects."""
    if not samples:
        raise ValueError("no samples to collate")
    return {
        "occupancy": np.stack([s.occupancy for s in samples]),
        "start": np.stack([s.start for s in samples]),
        "goal": np.stack([s.goal for s in samples]),
        "gt": np.stack([s.gt_trajectory for s in samples]),
        "A": np.stack([s.A for s in samples]),
        "bias": np.stack([s.bias for s in samples]),
        "centre": np.stack([s.centre for s in samples]),
        "mask": np.stack([s.mask for s in samples]),
    }


def _as_tensor(array, device: str, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array), dtype=dtype, device=device)


def train_step(policy: GaugeDiPPERPolicy, optimizer: torch.optim.Optimizer,
               batch: Dict[str, np.ndarray], lambda_max: float,
               alphas_cumprod: np.ndarray, rng: np.random.Generator,
               timestep: Optional[np.ndarray] = None, device: str = "cpu") -> Dict[str, Any]:
    """One optimiser step on the latent noise MSE."""
    gt = np.asarray(batch["gt"], dtype=np.float64)
    size = gt.shape[0]
    if timestep is None:
        timestep = rng.integers(0, len(alphas_cumprod), size=size)
    step = build_gauge_step(gt, batch["A"], batch["bias"], batch["centre"], batch["mask"],
                            timestep, lambda_max, alphas_cumprod, rng=rng, strict=True)

    image = _as_tensor(batch["occupancy"], device).permute(0, 3, 1, 2)
    start = _as_tensor(batch["start"], device)
    goal = _as_tensor(batch["goal"], device)
    obs_cond = policy.encode_obs(image, start, goal)

    prediction = policy(
        sample=_as_tensor(step.sample, device),
        timestep=_as_tensor(step.timestep, device, dtype=torch.long),
        obs_cond=obs_cond,
        region_A=_as_tensor(batch["A"], device),
        region_bias=_as_tensor(batch["bias"], device),
        region_centre=_as_tensor(batch["centre"], device),
        region_mask=_as_tensor(batch["mask"], device, dtype=torch.bool),
        gauge_scale_code=_as_tensor(step.gauge_scale_code, device),
        polygon_gate=_as_tensor(step.polygon_gate, device),
    )
    loss = noise_mse(prediction, _as_tensor(step.target, device))
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return {"loss": float(loss.detach().cpu()), "timestep": step.timestep.tolist(),
            "diagnostics": step.diagnostics}


def build_training_samples(pairs: Sequence[tuple[int, int]], dataset=None, adapter=None,
                           device: str = "cpu") -> tuple[List[GaugePolygonSample], List[Dict[str, Any]]]:
    """Build samples, rejecting every one whose regions or GT coverage are invalid."""
    samples: List[GaugePolygonSample] = []
    rejected: List[Dict[str, Any]] = []
    for mid, k in pairs:
        try:
            sample = build_gauge_sample(mid, k, dataset=dataset, adapter=adapter, device=device)
        except (NeuralIRISError, RegionValidityError, FloatingPointError, ValueError) as exc:
            rejected.append({"mid": int(mid), "traj": int(k), "reason": repr(exc)})
            continue
        if not sample.sample_valid:
            rejected.append({"mid": int(mid), "traj": int(k),
                             "reason": f"GT outside {int((~sample.valid_mask).sum())} regions"})
            continue
        samples.append(sample)
    return samples, rejected


def train(config: TrainConfig, dataset=None, adapter=None) -> Dict[str, Any]:
    """Run the minimal training loop and save the side-branch weights."""
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    device = config.device

    samples, rejected = build_training_samples(config.pairs, dataset=dataset,
                                               adapter=adapter, device=device)
    if not samples:
        raise RuntimeError(f"no valid training sample; rejected {len(rejected)}: {rejected[:3]}")

    batch = collate_samples(samples)
    lambda_max = config.lambda_max
    if lambda_max is None:
        g = gauge_values(batch["gt"], batch["centre"], batch["A"], batch["bias"], batch["mask"])
        lambda_max = calibrate_lambda_max(g) * config.lambda_scale

    policy = GaugeDiPPERPolicy.from_checkpoint(config.checkpoint, device=device)
    policy.freeze_base()
    policy.train()
    optimizer = torch.optim.Adam(list(policy.trainable_parameters()), lr=config.learning_rate)
    alphas_cumprod = diffusion_schedule(config.num_timesteps)["alphas_cumprod"]

    history: List[Dict[str, Any]] = []
    for step_index in range(int(config.steps)):
        stats = train_step(policy, optimizer, batch, float(lambda_max), alphas_cumprod, rng,
                           device=device)
        stats["step"] = step_index
        history.append(stats)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    side_state = {name: tensor.detach().cpu()
                  for name, tensor in policy.state_dict().items()
                  if not name.startswith("base.")}
    torch.save(side_state, output_dir / "gauge_side_branch.pt")
    summary = {
        "lambda_max": float(lambda_max),
        "samples": len(samples),
        "rejected": rejected,
        "steps": history,
        "frozen_base": True,
        "parameter_counts": policy.parameter_counts(),
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
