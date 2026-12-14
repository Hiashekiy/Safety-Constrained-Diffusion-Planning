"""Minimal Gauge training entry.

    GaugePolygonSample -> build_gauge_step -> GaugeDiPPERPolicy -> predicted noise
                      -> noise MSE -> backward + optimiser step -> checkpoint

The only loss is the latent noise MSE. The original DiPPeR network is frozen
explicitly here, and the optimiser only ever receives the Gauge side branch
(polygon encoder and Polygon-FiLM heads). The Gauge scale is fixed at lambda = 1,
so there is no scale encoder, no fusion and no lambda_max metadata.

The optimiser follows the official DiPPeR recipe: AdamW at lr 1e-4 with weight
decay 1e-6, and a cosine learning-rate schedule after 500 warmup steps. EMA is
not implemented, because the official decay could not be verified.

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
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..data.gauge_dataset import (GaugePolygonSample, TrajectoryTooShortError,
                                  build_gauge_sample)
from ..data.sample_cache import CachedSamples
from ..data.traj_map import InvalidMapPairError
from ..gauge.mapping import MAX_AMPLIFICATION, gauge_values
from ..gauge.schedule import (CONSTRAINED_LAMBDA, LATENT_NOISE_SCALE, NUM_TIMESTEPS, constrained_timesteps,
                                diffusion_schedule, phase_table)
from ..geometry.regions import RegionValidityError
from ..models.gauge_policy import GaugeDiPPERPolicy
from ..sampling.neural_iris_adapter import NeuralIRISError
from .noise_step import (build_gauge_step, build_guidance_step, guidance_timesteps,
                        noise_mse, trajectory_smoothness)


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
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    num_timesteps: int = NUM_TIMESTEPS
    device: str = "cpu"
    seed: int = 0
    cache_dir: Optional[str | Path] = None
    log_every: int = 50
    min_margin: float = 1.0 / MAX_AMPLIFICATION
    smooth_mu: float = 0.0
    off_label_prob: float = 0.0
    off_label_min_timestep: int = 40
    train_scope: str = "side"
    injection: bool = True
    high_band_prob: float = 0.5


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
               batch: Dict[str, np.ndarray],
               alphas_cumprod: np.ndarray, rng: np.random.Generator,
               timestep: Optional[np.ndarray] = None, device: str = "cpu",
               smooth_mu: float = 0.0, off_label_prob: float = 0.0,
               off_label_min_timestep: int = 40, injection: bool = True,
               band: str = "constrained") -> Dict[str, Any]:
    """One optimiser step on the latent noise MSE of one phase of the reverse loop.

    `band="constrained"` trains the fixed-constraint Gauge objective on reverse
    indices at or above GUIDANCE_STEPS. `band="guidance"` trains the plain DDPM
    objective on the unwarped trajectory for the indices below it, which is what
    the guidance phase actually runs at sampling time. A timestep that is not
    supplied is drawn from the band being trained.
    """
    gt = np.asarray(batch["gt"], dtype=np.float64)
    size = gt.shape[0]
    if timestep is None:
        timesteps = guidance_timesteps() if band == "guidance" else constrained_timesteps()
        timestep = rng.choice(timesteps, size=size)
    if band == "guidance":
        step = build_guidance_step(gt, timestep, alphas_cumprod, rng=rng)
    else:
        step = build_gauge_step(gt, batch["A"], batch["bias"], batch["centre"], batch["mask"],
                                timestep, alphas_cumprod, rng=rng, strict=True,
                                off_label_prob=off_label_prob,
                                off_label_min_timestep=off_label_min_timestep)

    image = _as_tensor(batch["occupancy"], device).permute(0, 3, 1, 2)
    start = _as_tensor(batch["start"], device)
    goal = _as_tensor(batch["goal"], device)
    obs_cond = policy.encode_obs(image, start, goal)

    if band == "guidance":
        prediction = policy(
            sample=_as_tensor(step.sample, device),
            timestep=_as_tensor(step.timestep, device, dtype=torch.long),
            obs_cond=obs_cond,
            polygon_gate=_as_tensor(step.polygon_gate, device),
            side=False,
        )
        # The pretrained network predicts epsilon almost exactly in this band
        # (eps-MSE ~6e-5), because at t >= 80 the input is ~95% noise. The
        # epsilon objective is therefore a sharp health probe: it reads ~6e-5 while
        # the band is intact and ~1.5 once fine-tuning on the constrained band has
        # destroyed it. Clean-space errors are unusable here, they are amplified by
        # 1 / alpha (up to 1000x) and diverge for every checkpoint.
        noise_loss = noise_mse(prediction, _as_tensor(step.target, device))
        optimizer.zero_grad(set_to_none=True)
        noise_loss.backward()
        grads = [parameter.grad.detach() for parameter in policy.parameters()
                 if parameter.grad is not None]
        grad_norm = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0
        learning_rate = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        return {"loss": float(noise_loss.detach().cpu()),
                "noise_loss": float(noise_loss.detach().cpu()),
                "smooth_penalty": None,
                "grad_norm": grad_norm,
                "learning_rate": learning_rate,
                "band": band,
                "timestep": step.timestep.tolist(), "diagnostics": step.diagnostics}

    prediction = policy(
        sample=_as_tensor(step.sample, device),
        timestep=_as_tensor(step.timestep, device, dtype=torch.long),
        obs_cond=obs_cond,
        region_A=_as_tensor(batch["A"], device),
        region_bias=_as_tensor(batch["bias"], device),
        region_centre=_as_tensor(batch["centre"], device),
        region_mask=_as_tensor(batch["mask"], device, dtype=torch.bool),
        polygon_gate=_as_tensor(step.polygon_gate, device),
        side=bool(injection),
    )
    noise_loss = noise_mse(prediction, _as_tensor(step.target, device))
    smooth = None
    if float(smooth_mu) > 0.0:
        smooth = trajectory_smoothness(
            prediction,
            _as_tensor(step.latent, device),
            step.timestep,
            _as_tensor(batch["centre"], device),
            _as_tensor(batch["A"], device),
            _as_tensor(batch["bias"], device),
            _as_tensor(batch["mask"], device, dtype=torch.bool),
            alphas_cumprod,
        )
    loss = noise_loss if smooth is None else noise_loss + float(smooth_mu) * smooth
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grads = [parameter.grad.detach() for parameter in policy.parameters()
             if parameter.grad is not None]
    grad_norm = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0
    learning_rate = float(optimizer.param_groups[0]["lr"])
    optimizer.step()
    return {"loss": float(loss.detach().cpu()),
            "noise_loss": float(noise_loss.detach().cpu()),
            "smooth_penalty": None if smooth is None else float(smooth.detach().cpu()),
            "grad_norm": grad_norm,
            "learning_rate": learning_rate,
            "band": band,
            "timestep": step.timestep.tolist(), "diagnostics": step.diagnostics}


def build_optimizer(parameters, learning_rate: float, weight_decay: float):
    """AdamW, the optimiser of the official DiPPeR training recipe."""
    return torch.optim.AdamW(parameters, lr=float(learning_rate),
                             weight_decay=float(weight_decay))


def cosine_warmup_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup, then cosine decay to zero: the official DiPPeR LR schedule.

    `step` is the number of optimiser steps already taken, so the first step runs
    at `lr / warmup_steps`, exactly like diffusers'
    `get_cosine_schedule_with_warmup`. A run shorter than the warmup never leaves
    the warmup ramp.
    """
    step = int(step)
    warmup_steps = int(warmup_steps)
    total_steps = int(total_steps)
    if warmup_steps > 0 and step < warmup_steps:
        return float(step) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = float(step - warmup_steps) / float(total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_training_samples(pairs: Sequence[tuple[int, int]], dataset=None, adapter=None,
                           device: str = "cpu") -> tuple[List[GaugePolygonSample], List[Dict[str, Any]]]:
    """Build samples, rejecting every one whose pairing, regions or GT coverage are invalid."""
    samples: List[GaugePolygonSample] = []
    rejected: List[Dict[str, Any]] = []
    for mid, k in pairs:
        try:
            sample = build_gauge_sample(mid, k, dataset=dataset, adapter=adapter, device=device)
        except (InvalidMapPairError, NeuralIRISError, RegionValidityError,
                TrajectoryTooShortError, FloatingPointError, ValueError) as exc:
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

    policy = GaugeDiPPERPolicy.from_checkpoint(config.checkpoint, device=device)
    policy.to(device)
    if config.train_scope not in ("side", "base", "full"):
        raise ValueError(
            f"train_scope must be 'side', 'base' or 'full', got {config.train_scope!r}")
    if config.train_scope != "full" and float(config.high_band_prob) > 0.0:
        raise ValueError("high_band_prob > 0 needs train_scope='full': the guidance band "
                         "only reaches the base network, so 'side' would train nothing there")
    if config.train_scope == "base":
        # Ablation arm: no polygon token is injected, so the side branch would get
        # exactly zero gradient. The frozen base is released and trained on its own.
        if config.injection:
            raise ValueError("train_scope='base' requires injection=False")
        trainable = list(policy.base.parameters())
    elif config.train_scope == "full":
        # the whole reverse loop: the base sees the unwarped guidance band and the
        # Gauge-mapped constrained band, the side branch only the constrained band
        # Ablation arm 'full without injection': the base still sees both bands, but with
        # gate 0 the side branch receives exactly zero gradient, so only the base is trainable.
        trainable = list(policy.base.parameters())
        if config.injection:
            trainable += list(policy.trainable_parameters())
    else:
        if not config.injection:
            raise ValueError("train_scope='side' requires injection=True; without the token "
                             "the side branch receives no gradient")
        policy.freeze_base()
        trainable = list(policy.trainable_parameters())
    policy.train()
    optimizer = build_optimizer(trainable, config.learning_rate, config.weight_decay)
    alphas_cumprod = diffusion_schedule(NUM_TIMESTEPS)["alphas_cumprod"]
    base_before = _fingerprint(policy.base)
    side_before = [parameter.detach().clone() for parameter in trainable]

    per_epoch = max(1, math.ceil(usable_count / int(config.batch_size)))
    total_steps = int(config.epochs) * per_epoch if config.epochs else int(config.steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_warmup_factor(step, int(config.warmup_steps), total_steps),
    )

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    side_path = output_dir / "gauge_side_branch.pt"
    full_path = output_dir / "full_state.pt"
    history: List[Dict[str, Any]] = []
    band_stats = {name: {"steps": 0, "loss_sum": 0.0} for name in ("guidance", "constrained")}
    step_index = 0
    epoch = 0

    def snapshot(complete: bool) -> Dict[str, Any]:
        base_after = _fingerprint(policy.base)
        return {
            "optimizer": {
                "type": type(optimizer).__name__,
                "learning_rate": float(config.learning_rate),
                "weight_decay": float(config.weight_decay),
                "warmup_steps": int(config.warmup_steps),
                "lr_schedule": "cosine_with_warmup",
                # EMA is deliberately absent: the official decay could not be
                # verified, and inventing one would be a new default, not a fix.
                "ema": False,
            },
            "schedule": phase_table(),
            "constrained_lambda": CONSTRAINED_LAMBDA,
            "latent_noise_scale": LATENT_NOISE_SCALE,
            "smooth_mu": float(config.smooth_mu),
            "off_label_prob": float(config.off_label_prob),
            "off_label_min_timestep": int(config.off_label_min_timestep),
            "high_band_prob": float(config.high_band_prob),
            "band_stats": {name: {"steps": value["steps"],
                                  "mean_loss": (value["loss_sum"] / value["steps"]
                                                if value["steps"] else None)}
                           for name, value in band_stats.items()},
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
            "train_scope": config.train_scope,
            "injection": bool(config.injection),
            "frozen_base": config.train_scope == "side",
            "trained_modules": ((["base", "side"] if config.injection else ["base"])
                                if config.train_scope == "full" else [config.train_scope]),
            "base_fingerprint_before": base_before,
            "base_fingerprint_after": base_after,
            "base_unchanged": base_before == base_after,
            "trained_param_delta_l2": _side_delta(trainable, side_before),
            "side_param_delta_l2": _side_delta(trainable, side_before),
            "side_branch": (str(side_path)
                            if config.train_scope in ("side", "full") else None),
            "full_state": (str(full_path)
                           if config.train_scope in ("base", "full") else None),
            "device": device,
            "cuda_peak_memory_mb": (round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
                                    if str(device).startswith("cuda") else None),
            "parameter_counts": policy.parameter_counts(),
        }

    def save(complete: bool) -> None:
        if config.train_scope in ("base", "full"):
            if config.train_scope == "full":
                policy.save_side_branch(side_path)
            # the whole policy is written: eval loads it with --full-state, and the
            # side branch it carries is the untouched zero-initialised one
            torch.save({"state_dict": {name: tensor.detach().cpu()
                                       for name, tensor in policy.state_dict().items()},
                        "latent_noise_scale": LATENT_NOISE_SCALE,
                        "train_scope": config.train_scope,
                        "injection": bool(config.injection)},
                       str(full_path))
            if config.epochs and epoch and epoch % 5 == 0:
                # behaviour guardrail: the plain DiPPeR loop must still denoise, so
                # keep a copy every five epochs to check that offline
                shutil.copyfile(full_path, output_dir / f"full_state_ep{epoch:02d}.pt")
        else:
            policy.save_side_branch(side_path)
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
            band = ("guidance"
                    if (float(config.high_band_prob) > 0.0
                        and rng.random() < float(config.high_band_prob))
                    else "constrained")
            stats = train_step(policy, optimizer, batch, alphas_cumprod, rng, device=device,
                               smooth_mu=float(config.smooth_mu),
                               off_label_prob=float(config.off_label_prob),
                               off_label_min_timestep=int(config.off_label_min_timestep),
                               injection=bool(config.injection), band=band)
            band_stats[band]["steps"] += 1
            band_stats[band]["loss_sum"] += float(stats["loss"])
            scheduler.step()
            stats["step"] = step_index
            stats["epoch"] = epoch
            stats["batch"] = [int(i) for i in chosen]
            history.append(stats)
            step_index += 1
            if config.log_every and step_index % int(config.log_every) == 0:
                recent = history[-int(config.log_every):]
                by_band = " ".join(
                    "%s %.4f" % (name, float(np.mean([s["loss"] for s in recent
                                                      if s.get("band") == name])))
                    for name in ("guidance", "constrained")
                    if any(s.get("band") == name for s in recent))
                print("  epoch %3d  step %6d/%d  loss %.6f (mean %.6f)  grad %.6f  %s"
                      % (epoch, step_index, total_steps, stats["loss"],
                         float(np.mean([s["loss"] for s in recent])), stats["grad_norm"],
                         by_band),
                      flush=True)
                if config.train_scope != "base":
                    # a full-state checkpoint is ~340 MB: the base arm saves once per
                    # epoch, not every log interval, or the run writes hundreds of GB
                    save(complete=False)
        if config.epochs:
            epoch += 1
            save(complete=False)

    save(complete=True)
    return snapshot(complete=True)
