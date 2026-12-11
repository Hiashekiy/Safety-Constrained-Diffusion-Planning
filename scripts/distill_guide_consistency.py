"""Guide-only distillation inspired by RACTD, using DiPPeR's two-call interface.

The teacher is the original deployed guide, rolled from the same Gaussian noise.
The student learns a clean guide at both calls, with a denoising anchor on expert
data and a map clearance objective in place of RACTD's learned return model.
"""
from __future__ import annotations

import argparse
import json
from math import ceil
from time import monotonic
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

from eval_hard import BASE, ROOT, SEEDS, MazeDataset, build_gauge_sample, to_m
from safety_diffusion.data.sample_cache import CachedSamples
from safety_diffusion.data.traj_map import RES, wall_hits
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import NeuralIRISAdapter
from safety_diffusion.sampling.regions import regions_from_guide
from safety_diffusion.training import GaugeSampler
from safety_diffusion.training.inference import CLIP_SAMPLE_RANGE

ORIGINAL_SIDE = ROOT / "outputs/gauge_train_200maps/gauge_side_branch.pt"
FROZEN = ROOT / "outputs/eval_hard/frozen_maps.json"


class GuideReady(Exception):
    """Stop the deployed sampler exactly at the handoff to region construction."""


def build_policy(device, checkpoint):
    policy = GaugeDiPPERPolicy.from_checkpoint(BASE, device=device)
    if checkpoint is None:
        policy.load_side_branch(ORIGINAL_SIDE)
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        policy.load_state_dict(state.get("state_dict", state), strict=True)
    return policy.to(device).eval()


def deployed_guide(sampler, image, start, goal, length, seed):
    def capture(guide, _device):
        raise GuideReady(guide)

    try:
        sampler.sample(image=image, start=start.cpu(), goal=goal.cpu(), length=length,
                       seed=seed, region_provider=capture)
    except GuideReady as ready:
        return ready.args[0]
    raise RuntimeError("sampler never reached its guide handoff")


def pin_endpoints(traj, start, goal):
    return torch.cat((start[:, None], traj[:, 1:-1], goal[:, None]), dim=1)


def predict_eps(policy, obs, state, t):
    times = torch.full((state.shape[0],), int(t), dtype=torch.long, device=state.device)
    return policy(sample=state.float(), timestep=times, obs_cond=obs, side=False).to(state.dtype)


def two_call_guide(policy, obs, state, start, goal, timesteps, alphas):
    """Differentiable equivalent of the deployed two-call guide and its first clean estimate."""
    first, switch = timesteps
    state = pin_endpoints(state, start, goal)
    eps = predict_eps(policy, obs, state, first)
    first_raw = (state - np.sqrt(1.0 - alphas[first]) * eps) / np.sqrt(alphas[first])
    first_clean = first_raw.clamp(-CLIP_SAMPLE_RANGE, CLIP_SAMPLE_RANGE)
    second = np.sqrt(alphas[switch]) * first_clean + np.sqrt(1.0 - alphas[switch]) * eps
    second = pin_endpoints(second, start, goal)
    eps = predict_eps(policy, obs, second, switch)
    final_raw = (second - np.sqrt(1.0 - alphas[switch]) * eps) / np.sqrt(alphas[switch])
    final_clean = pin_endpoints(final_raw.clamp(-CLIP_SAMPLE_RANGE, CLIP_SAMPLE_RANGE), start, goal)
    return final_clean, pin_endpoints(first_raw, start, goal), pin_endpoints(final_raw, start, goal)


def occupancy_clearance(blocked):
    # Distance to the opposite class, in metres. Treat the exterior as blocked.
    mask = np.pad(blocked.astype(bool), 1, constant_values=True)
    signed = (distance_transform_edt(~mask) - distance_transform_edt(mask)) * RES
    return signed[1:-1, 1:-1]


def clearance_loss(guide, clearance):
    # Score segment interiors as well as vertices so a jump can incur a wall penalty.
    fractions = torch.arange(16, device=guide.device, dtype=guide.dtype) / 16
    points = torch.lerp(guide[:, :-1, None], guide[:, 1:, None], fractions[None, None, :, None])
    distance = F.grid_sample(clearance, points.float(), align_corners=False, padding_mode="border")
    return F.relu(0.15 - distance).mean()


def tensors(samples, device):
    image = torch.as_tensor(np.stack([x.occupancy for x in samples]), device=device).permute(0, 3, 1, 2)
    start = torch.as_tensor(np.stack([x.start for x in samples]), device=device, dtype=torch.float32)
    goal = torch.as_tensor(np.stack([x.goal for x in samples]), device=device, dtype=torch.float32)
    return image, start, goal


def train(args):
    rng = np.random.default_rng(args.seed)
    cache = CachedSamples(args.cache_dir)
    held_out = {p["map"] for p in json.loads(args.frozen_maps.read_text(encoding="utf-8"))}
    indices = [i for i, path in enumerate(cache.paths) if int(path.stem.split("_")[1]) not in held_out]
    if not indices:
        raise ValueError("no cached training samples outside the frozen evaluation maps")
    teacher = build_policy(args.device, args.teacher)
    teacher.requires_grad_(False)
    student = build_policy(args.device, args.teacher)
    student.requires_grad_(False)
    student.base.requires_grad_(True)
    optimizer = torch.optim.AdamW(student.base.parameters(), lr=args.lr, weight_decay=1e-6)
    alphas = diffusion_schedule()["alphas_cumprod"]
    teacher_sampler = GaugeSampler(teacher, alphas_cumprod=alphas, device=args.device,
                                   guidance_steps=args.teacher_calls, constrained_steps=4)
    student_sampler = GaugeSampler(student, alphas_cumprod=alphas, device=args.device,
                                   guidance_steps=2, constrained_steps=4)
    timesteps = student_sampler.timesteps[:2]
    batch_size = min(args.batch_size, len(indices))
    if args.epochs is not None:
        total_steps = args.epochs * ceil(len(indices) / batch_size)
        def batches():
            for _ in range(args.epochs):
                order = rng.permutation(indices)
                for offset in range(0, len(order), batch_size):
                    yield order[offset:offset + batch_size]
        batch_indices = batches()
    else:
        total_steps = args.steps or 200
        batch_indices = (rng.choice(indices, batch_size, replace=False) for _ in range(total_steps))
    print(f"cache={len(cache)} training={len(indices)} held_out={len(cache) - len(indices)} "
          f"batch={batch_size} steps={total_steps} epochs={args.epochs}", flush=True)
    history = []
    seen = set()
    started = monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    for step, picks in enumerate(batch_indices, start=1):
        batch = [cache[int(i)] for i in picks]
        image, start, goal = tensors(batch, args.device)
        gt = torch.as_tensor(np.stack([x.gt_trajectory for x in batch]), device=args.device, dtype=torch.float64)
        seed = int(rng.integers(2**32))
        # Draw the same initial state without changing the teacher sampler's RNG stream.
        noise = np.random.default_rng(seed).standard_normal(tuple(gt.shape))
        with torch.no_grad():
            reference = deployed_guide(teacher_sampler, image, start, goal, gt.shape[1], seed)
        target = torch.as_tensor(reference, device=args.device, dtype=torch.float64)
        initial = torch.as_tensor(noise, device=args.device, dtype=torch.float64)
        obs = student.encode_obs(image, start, goal)
        guide, first, final = two_call_guide(student, obs, initial, start, goal, timesteps, alphas)
        if step == 1:
            with torch.no_grad():
                expected = deployed_guide(student_sampler, image, start, goal, gt.shape[1], seed)
                error = float(np.max(np.abs(expected - guide.detach().cpu().numpy())))
                if error > 2e-4:
                    raise RuntimeError(f"student rollout differs from deployment by {error:.6g}")
                print(f"deployment parity max error: {error:.3g}", flush=True)

        # Supervise the pre-clip estimate to retain gradients on saturated points.
        imitation = F.smooth_l1_loss(final, target, beta=0.1)
        # At the initial, nearly pure-noise step, unweighted x0 error
        # amplifies tiny epsilon errors by 1/sqrt(alpha). Compare in epsilon units.
        first_residual = ((first - target) * np.sqrt(alphas[timesteps[0]] /
                                                    (1.0 - alphas[timesteps[0]])))
        consistency = F.smooth_l1_loss(first_residual, torch.zeros_like(first_residual), beta=0.1)
        switch = timesteps[-1]
        eps = torch.as_tensor(rng.standard_normal(tuple(gt.shape)), device=args.device, dtype=gt.dtype)
        noisy = pin_endpoints(np.sqrt(alphas[switch]) * gt + np.sqrt(1.0 - alphas[switch]) * eps,
                              start, goal)
        denoising = F.mse_loss(predict_eps(student, obs, noisy, switch)[:, 1:-1], eps[:, 1:-1])
        field = torch.as_tensor(np.stack([occupancy_clearance(x.blocked) for x in batch]),
                                device=args.device, dtype=torch.float32).unsqueeze(1)
        clearance = clearance_loss(guide, field)
        loss = imitation + 0.25 * consistency + 0.05 * denoising + args.clearance_weight * clearance
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite guide loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.base.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        metrics = dict(step=step, loss=loss.item(), clean=imitation.item(), consistency=consistency.item(),
                       denoising=denoising.item(), clearance=clearance.item(), grad=norm.item())
        seen.update(map(int, picks))
        metrics.update(unique_samples=len(seen), elapsed_s=round(monotonic() - started, 2))
        history.append(metrics)
        if step == 1 or step % args.log_every == 0 or step == total_steps:
            print(metrics, flush=True)
    if args.epochs is not None and len(seen) != len(indices):
        raise RuntimeError("full dataset pass did not cover all eligible trajectories")
    torch.save({k: v.detach().cpu() for k, v in student.state_dict().items()}, args.out / "full_state.pt")
    (args.out / "train.json").write_text(json.dumps({"teacher_calls": args.teacher_calls,
        "student_timesteps": timesteps, "training_samples": len(indices),
        "unique_samples": len(seen), "epochs": args.epochs, "history": history}, indent=2), encoding="utf-8")


def evaluate(args):
    policy = build_policy(args.device, args.checkpoint)
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, guidance_steps=args.calls, constrained_steps=4)
    dataset = MazeDataset()
    adapter = NeuralIRISAdapter(device=args.device)
    rows = []
    for item in json.loads(args.frozen_maps.read_text(encoding="utf-8")):
        sample = build_gauge_sample(item["map"], item["traj"], dataset=dataset, adapter=adapter,
                                    device=args.device)
        image, start, goal = tensors([sample], args.device)
        for seed in SEEDS:
            guide = deployed_guide(sampler, image, start, goal, len(sample.gt_trajectory), seed)[0]
            physical = guide * 5.0
            ade = np.linalg.norm(to_m(guide) - to_m(sample.gt_trajectory), axis=1).mean()
            segments = physical[1:] - physical[:-1]
            counts = np.maximum(1, np.ceil(np.linalg.norm(segments, axis=1) / (RES / 2))).astype(int)
            sampled = np.concatenate([p + np.arange(n)[:, None] / n * v
                                      for p, v, n in zip(physical[:-1], segments, counts)] + [physical[-1:]])
            row = dict(map=item["map"], traj=item["traj"], seed=seed, ade_m=float(ade),
                       wall_hits=wall_hits(sample.blocked, sampled), region_ok=False)
            try:
                seq, _ = regions_from_guide(physical, sample.blocked, adapter, on_invalid="copy_previous")
                row["region_ok"] = bool(seq.valid)
                if not seq.valid:
                    row["region_error"] = "invalid region sequence"
            except Exception as exc:
                row["region_error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    report = dict(calls=args.calls, n=len(rows), region_ok=sum(r["region_ok"] for r in rows),
                  wall_free=sum(r["wall_hits"] == 0 for r in rows),
                  ade_m=float(np.mean([r["ade_m"] for r in rows])), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    trainer.add_argument("--teacher", type=Path, help="optional full checkpoint for the frozen teacher")
    trainer.add_argument("--teacher-calls", type=int, default=20)
    duration = trainer.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, help="random batches for a short trial (default 200)")
    duration.add_argument("--epochs", type=int, help="complete passes over the training split")
    trainer.add_argument("--batch-size", type=int, default=4)
    trainer.add_argument("--lr", type=float, default=1e-5)
    trainer.add_argument("--clearance-weight", type=float, default=0.2)
    trainer.add_argument("--seed", type=int, default=0)
    trainer.add_argument("--log-every", type=int, default=25)
    evaluator = commands.add_parser("eval")
    evaluator.add_argument("--checkpoint", type=Path, help="omit to evaluate the original teacher")
    evaluator.add_argument("--calls", type=int, required=True)
    for cmd in (trainer, evaluator):
        cmd.add_argument("--frozen-maps", type=Path, default=FROZEN)
        cmd.add_argument("--device", default="cuda")
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        requested = args.epochs if args.epochs is not None else args.steps
        if min(args.batch_size, args.log_every) < 1 or (requested is not None and requested < 1):
            parser.error("steps, epochs, batch-size and log-every must be positive")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
