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
maps already ignore.

With `cache_dir` the samples are read lazily from disk, one mini-batch at a
time, so a full run neither rebuilds the 48-minute preprocessing nor holds every
sample in memory.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.gauge_dataset import GaugePolygonSample, build_gauge_sample
from ..data.sample_cache import CachedSamples
from ..data.traj_map import InvalidMapPairError
from ..gauge.mapping import MAX_AMPLIFICATION, gauge_values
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
    epochs: Optional[int] = None
    batch_size: int = 1
    learning_rate: float = 1e-4
    num_timesteps: int = NUM_TIMESTEPS
    device: str = "cpu"
    seed: int = 0
    lambda_max: Optional[float] = None
    lambda_scale: float = 1.0
    cache_dir: Optional[str | Path] = None
    log_every: int = 50
    min_margin: float = 1.0 / MAX_AMPLIFICATION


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
    """Run the training loop over mini-batches and save the side branch.

    Sources, in priority order: `config.cache_dir` (lazy disk cache),
    `samples` (already built), then `config.pairs` (build on the fly).
    """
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
    cached: Optional[CachedSamples] = None
    if config.cache_dir is not None:
        cached = CachedSamples(config.cache_dir)
        source: Any = cached
    elif samples is not None:
        source = list(samples)
        invalid = [s for s in source if not s.sample_valid]
        if invalid:
            raise ValueError(f"{len(invalid)} supplied samples have GT points outside their regions")
    else:
        source, rejected = build_training_samples(config.pairs, dataset=dataset,
                                                   adapter=adapter, device=device)
    total = len(source)
    if total == 0:
        raise RuntimeError(f"no valid training sample; rejected {len(rejected)}: {rejected[:3]}")

    # A GT point closer to its region boundary than 1 / MAX_AMPLIFICATION cannot be
    # inverse-mapped at lambda = 1: the latent label would be stretched by more than
    # MAX_AMPLIFICATION and build_gauge_step would refuse the step. Such samples are
    # excluded here and reported, never trained on with a clipped label.
    usable: List[int] = []
    excluded: List[Dict[str, Any]] = []
    for index in range(total):
        sample = source[index]
        margin = float(1.0 - gauge_values(sample.gt_trajectory, sample.centre, sample.A,
                                          sample.bias, sample.mask).max())
        if margin < float(config.min_margin):
            excluded.append({"index": index, "min_margin": margin})
        else:
            usable.append(index)
    if not usable:
        raise RuntimeError(
            f"every sample has a GT margin below {config.min_margin}: "
            f"excluded {len(excluded)}")
    usable_array = np.asarray(usable, dtype=np.int64)
    usable_count = int(usable_array.size)

    lambda_max = config.lambda_max
    if lambda_max is None and cached is not None:
        lambda_max = cached.lambda_max
    if lambda_max is None:
        values = [gauge_values(s.gt_trajectory, s.centre, s.A, s.bias, s.mask) for s in source]
        lambda_max = calibrate_lambda_max(np.concatenate(values)) * config.lambda_scale

    policy = GaugeDiPPERPolicy.from_checkpoint(config.checkpoint, device=device)
    policy.to(device)
    policy.freeze_base()
    policy.train()
    trainable = list(policy.trainable_parameters())
    optimizer = torch.optim.Adam(trainable, lr=config.learning_rate)
    alphas_cumprod = diffusion_schedule(NUM_TIMESTEPS)["alphas_cumprod"]
    base_before = _fingerprint(policy.base)
    side_before = [parameter.detach().clone() for parameter in trainable]

    per_epoch = max(1, math.ceil(usable_count / int(config.batch_size)))
    total_steps = int(config.epochs) * per_epoch if config.epochs else int(config.steps)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    side_path = output_dir / "gauge_side_branch.pt"
    history: List[Dict[str, Any]] = []
    step_index = 0
    epoch = 0

    def snapshot(complete: bool) -> Dict[str, Any]:
        base_after = _fingerprint(policy.base)
        return {
            "lambda_max": float(lambda_max),
            "cache_dir": None if config.cache_dir is None else str(config.cache_dir),
            "epochs_requested": None if config.epochs is None else int(config.epochs),
            "samples": usable_count,
            "samples_available": total,
            "min_margin": float(config.min_margin),
            "excluded_low_margin": excluded,
            "batch_size": int(config.batch_size),
            "steps_per_epoch": per_epoch,
            "total_steps": total_steps,
            "step": step_index,
            "epoch": epoch,
            "complete": complete,
            "rejected": rejected,
            "steps": history,
            "frozen_base": True,
            "base_fingerprint_before": base_before,
            "base_fingerprint_after": base_after,
            "base_unchanged": base_before == base_after,
            "side_param_delta_l2": _side_delta(trainable, side_before),
            "side_branch": str(side_path),
            "device": device,
            "cuda_peak_memory_mb": (round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
                                    if str(device).startswith("cuda") else None),
            "parameter_counts": policy.parameter_counts(),
        }

    def save(complete: bool) -> None:
        policy.save_side_branch(side_path, lambda_max=float(lambda_max))
        (output_dir / "train_summary.json").write_text(
            json.dumps(snapshot(complete), indent=2, default=str), encoding="utf-8")

    while step_index < total_steps:
        if config.epochs:
            # one epoch is one full pass: every sample is used exactly once, so the
            # tail mini-batch may be shorter than batch_size
            order = rng.permutation(usable_count)
            batches = [usable_array[order[start:start + int(config.batch_size)]]
                       for start in range(0, usable_count, int(config.batch_size))]
        else:
            # step mode draws full-size mini-batches without replacement
            picks = rng.choice(usable_count, size=min(int(config.batch_size), usable_count),
                               replace=False)
            batches = [usable_array[picks]]
        for chosen in batches:
            if step_index >= total_steps:
                break
            batch = collate_samples([source[int(i)] for i in chosen])
            stats = train_step(policy, optimizer, batch, float(lambda_max), alphas_cumprod, rng,
                               device=device)
            stats["step"] = step_index
            stats["epoch"] = epoch
            stats["batch"] = [int(i) for i in chosen]
            history.append(stats)
            step_index += 1
            if config.log_every and step_index % int(config.log_every) == 0:
                recent = history[-int(config.log_every):]
                print("  epoch %3d  step %6d/%d  loss %.6f (mean %.6f)  grad %.6f"
                      % (epoch, step_index, total_steps, stats["loss"],
                         float(np.mean([s["loss"] for s in recent])), stats["grad_norm"]),
                      flush=True)
                save(complete=False)
        if config.epochs:
            epoch += 1
            save(complete=False)

    save(complete=True)
    return snapshot(complete=True)
