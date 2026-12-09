"""Minimal Gauge training entry.

    GaugePolygonSample -> build_gauge_step -> GaugeDiPPERPolicy -> predicted noise
                      -> noise MSE -> backward + optimiser step -> checkpoint

The only loss is the latent noise MSE. The original DiPPeR network is frozen
explicitly here, and the optimiser only ever receives the Gauge side branch
(polygon encoder, Gauge scale encoder, fusion and Polygon-FiLM heads).

Samples do not share a halfspace count: Neural-IRIS returns one separating
halfspace per obstacle boundary pixel, so `M` differs between maps and between
regions. `collate_samples` therefore pads every sample to the batch maximum with
`A = 0`, `bias = 0`, `mask = False`, which the Polygon Encoder and the Gauge
maps already ignore, and `train` iterates mini-batches instead of feeding the
whole dataset at once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.gauge_dataset import GaugePolygonSample, build_gauge_sample
from ..data.traj_map import InvalidMapPairError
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
    pairs: Sequence[tuple[int, int]] = ()
    steps: int = 1
    batch_size: int = 1
    learning_rate: float = 1e-4
    num_timesteps: int = NUM_TIMESTEPS
    device: str = "cpu"
    seed: int = 0
    lambda_max: Optional[float] = None
    lambda_scale: float = 1.0


def collate_samples(samples: Sequence[GaugePolygonSample]) -> Dict[str, np.ndarray]:
    """Stack samples into batched arrays, padding the halfspace axis to the batch max."""
    samples = list(samples)
    if not samples:
        raise ValueError("no samples to collate")
    length = int(samples[0].A.shape[0])
    m_batch = max(int(s.A.shape[1]) for s in samples)
    size = len(samples)

    A = np.zeros((size, length, m_batch, 2), dtype=np.float64)
    bias = np.zeros((size, length, m_batch), dtype=np.float64)
    mask = np.zeros((size, length, m_batch), dtype=bool)
    for i, sample in enumerate(samples):
        if int(sample.A.shape[0]) != length:
            raise ValueError(f"sample {i} has {sample.A.shape[0]} regions, expected {length}")
        m = int(sample.A.shape[1])
        A[i, :, :m] = sample.A
        bias[i, :, :m] = sample.bias
        mask[i, :, :m] = sample.mask

    return {
        "occupancy": np.stack([s.occupancy for s in samples]),
        "start": np.stack([s.start for s in samples]),
        "goal": np.stack([s.goal for s in samples]),
        "gt": np.stack([s.gt_trajectory for s in samples]),
        "A": A,
        "bias": bias,
        "centre": np.stack([s.centre for s in samples]),
        "mask": mask,
    }


def _as_tensor(array, device: str, dtype=torch.float32) -> torch.Tensor:
    return torch.as_tensor(np.asarray(array), dtype=dtype, device=device)


def _fingerprint(module: torch.nn.Module) -> float:
    """Cheap checksum of every tensor of a module, to prove it did not move."""
    total = 0.0
    for tensor in module.state_dict().values():
        total += float(tensor.detach().double().abs().sum())
    return total


def _side_delta(parameters, reference) -> float:
    """L2 distance between the current side-branch parameters and a saved copy."""
    total = 0.0
    for parameter, before in zip(parameters, reference):
        total += float(((parameter.detach() - before) ** 2).sum())
    return float(np.sqrt(total))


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
    grads = [parameter.grad.detach() for parameter in policy.trainable_parameters()
             if parameter.grad is not None]
    grad_norm = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0
    optimizer.step()
    return {"loss": float(loss.detach().cpu()), "grad_norm": grad_norm,
            "timestep": step.timestep.tolist(), "diagnostics": step.diagnostics}


def build_training_samples(pairs: Sequence[tuple[int, int]], dataset=None, adapter=None,
                           device: str = "cpu") -> tuple[List[GaugePolygonSample], List[Dict[str, Any]]]:
    """Build samples, rejecting every one whose pairing, regions or GT coverage are invalid."""
    samples: List[GaugePolygonSample] = []
    rejected: List[Dict[str, Any]] = []
    for mid, k in pairs:
        try:
            sample = build_gauge_sample(mid, k, dataset=dataset, adapter=adapter, device=device)
        except (InvalidMapPairError, NeuralIRISError, RegionValidityError,
                FloatingPointError, ValueError) as exc:
            rejected.append({"mid": int(mid), "traj": int(k), "reason": repr(exc)})
            continue
        if not sample.sample_valid:
            rejected.append({"mid": int(mid), "traj": int(k),
                             "reason": f"GT outside {int((~sample.valid_mask).sum())} regions"})
            continue
        samples.append(sample)
    return samples, rejected


def train(config: TrainConfig, dataset=None, adapter=None,
          samples: Optional[Sequence[GaugePolygonSample]] = None) -> Dict[str, Any]:
    """Run the minimal training loop over mini-batches and save the side branch."""
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    device = config.device
    if int(config.num_timesteps) != NUM_TIMESTEPS:
        raise ValueError(
            f"the Gauge schedule and build_gauge_step are only defined for "
            f"{NUM_TIMESTEPS} diffusion steps, got {config.num_timesteps}"
        )
    if int(config.batch_size) < 1:
        raise ValueError("batch_size must be at least 1")

    rejected: List[Dict[str, Any]] = []
    if samples is None:
        samples, rejected = build_training_samples(config.pairs, dataset=dataset,
                                                   adapter=adapter, device=device)
    else:
        samples = list(samples)
        invalid = [s for s in samples if not s.sample_valid]
        if invalid:
            raise ValueError(f"{len(invalid)} supplied samples have GT points outside their regions")
    if not samples:
        raise RuntimeError(f"no valid training sample; rejected {len(rejected)}: {rejected[:3]}")

    lambda_max = config.lambda_max
    if lambda_max is None:
        values = [gauge_values(s.gt_trajectory, s.centre, s.A, s.bias, s.mask) for s in samples]
        lambda_max = calibrate_lambda_max(np.concatenate(values)) * config.lambda_scale

    policy = GaugeDiPPERPolicy.from_checkpoint(config.checkpoint, device=device)
    policy.freeze_base()
    policy.train()
    trainable = list(policy.trainable_parameters())
    optimizer = torch.optim.Adam(trainable, lr=config.learning_rate)
    alphas_cumprod = diffusion_schedule(NUM_TIMESTEPS)["alphas_cumprod"]
    base_before = _fingerprint(policy.base)
    side_before = [parameter.detach().clone() for parameter in trainable]

    order = np.arange(len(samples))
    history: List[Dict[str, Any]] = []
    for step_index in range(int(config.steps)):
        if int(config.batch_size) >= len(samples):
            chosen = order
        else:
            chosen = rng.choice(order, size=int(config.batch_size), replace=False)
        batch = collate_samples([samples[int(i)] for i in chosen])
        stats = train_step(policy, optimizer, batch, float(lambda_max), alphas_cumprod, rng,
                           device=device)
        stats["step"] = step_index
        stats["batch"] = [int(i) for i in chosen]
        history.append(stats)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    side_path = output_dir / "gauge_side_branch.pt"
    policy.save_side_branch(side_path, lambda_max=float(lambda_max))
    base_after = _fingerprint(policy.base)
    summary = {
        "lambda_max": float(lambda_max),
        "samples": len(samples),
        "batch_size": int(config.batch_size),
        "rejected": rejected,
        "steps": history,
        "frozen_base": True,
        "base_fingerprint_before": base_before,
        "base_fingerprint_after": base_after,
        "base_unchanged": base_before == base_after,
        "side_param_delta_l2": _side_delta(trainable, side_before),
        "side_branch": str(side_path),
        "parameter_counts": policy.parameter_counts(),
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary
