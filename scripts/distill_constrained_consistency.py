"""Distill the deployed, search-conditioned Gauge rollout into fewer calls."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from math import ceil
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from distill_guide_consistency import (FROZEN, ROOT, GaugeSampler, MazeDataset,
    SEEDS, build_gauge_sample, build_policy, clearance_loss,
    diffusion_schedule, occupancy_clearance, pin_endpoints, tensors)
from safety_diffusion.sampling.ray_iris_adapter import make_iris_adapter
from eval_hard import crease, to_m
from safety_diffusion.data.sample_cache import CachedSamples
from safety_diffusion.data.traj_map import RES, wall_hits
from safety_diffusion.gauge import gauge_values
from safety_diffusion.gauge.schedule import CONSTRAINED_LAMBDA, LATENT_NOISE_SCALE
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box
from safety_diffusion.sampling.safe_guide import search_safe_path, simplify_path, smooth_path
from safety_diffusion.training.inference import InverseMapFailure
from safety_diffusion.training.noise_step import gauge_forward_torch

GUIDE = ROOT / "outputs/guide_consistency_full/full_state.pt"


class RejectedScenario(RuntimeError):
    """Search, region construction, or endpoint inverse failed."""


def make_sampler(policy, device, calls, timesteps=None, no_inject=False, constrained_noise=0.0):
    return GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                        device=device, guidance_steps=2, constrained_steps=calls,
                        constrained_timesteps=timesteps, side_branch=not no_inject,
                        constrained_noise_scale=constrained_noise)


def searched_regions(guide, blocked, adapter, inflation, clearance_beta=0.0):
    try:
        path, _ = search_safe_path(blocked, guide, inflation_cells=inflation,
                                   clearance_beta=clearance_beta)
    except RuntimeError as exc:
        raise RejectedScenario("search") from exc
    try:
        smooth = simplify_path(smooth_path(path, iterations=3), tolerance_m=0.05)
        seq, _ = regions_from_guide(smooth - 5.0, blocked, adapter, on_invalid="copy_previous")
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        raise RejectedScenario("regions") from exc
    if not seq.valid:
        raise RejectedScenario("unverified regions")
    return tuple(x[None] for x in regions_to_unit_box(seq))


def trace_scenario(sample, seed, teacher, adapter, inflation):
    image, start, goal = tensors([sample], teacher.device)
    try:
        result = teacher.sample(image=image, start=start.cpu(), goal=goal.cpu(), seed=seed,
                                region_provider=lambda guide, _: searched_regions(
                                    guide[0], sample.blocked, adapter, inflation),
                                record_steps=True)
    except InverseMapFailure as exc:
        raise RejectedScenario("endpoint inverse") from exc
    state = next(step["initial_latent"] for step in result["trajectory_steps"]
                 if "initial_latent" in step)
    target = result["trajectory"]
    if not np.isfinite(target).all():
        raise RejectedScenario("nonfinite teacher")
    return state, result["regions"], target


def stack_regions(scenarios, device):
    edges = max(regions[0].shape[-2] for _, regions, _ in scenarios)
    matrices, biases, centres, masks = [], [], [], []
    for _, (A, bias, centre, mask), _ in scenarios:
        pad = edges - A.shape[-2]
        matrices.append(np.pad(A, ((0, 0), (0, 0), (0, pad), (0, 0))))
        biases.append(np.pad(bias, ((0, 0), (0, 0), (0, pad))))
        masks.append(np.pad(mask, ((0, 0), (0, 0), (0, pad))))
        centres.append(centre)
    return tuple(torch.as_tensor(np.concatenate(x), device=device, dtype=dtype)
                 for x, dtype in ((matrices, torch.float64), (biases, torch.float64),
                                  (centres, torch.float64), (masks, torch.bool)))


def student_rollout(sampler, obs, state, start, goal, regions, no_inject=False,
                    model_noise=None):
    """Differentiable deployment rollout, including endpoint pinning and t=0.

    `no_inject` drops the polygon token, so the constrained steps run the same
    base network as the guidance phase. `model_noise` optionally supplies one
    torch draw per posterior-noise site, in the sampler's order, which lets the
    rollout replay exactly the realisation a real `GaugeSampler.sample` draws.
    """
    policy = sampler.policy
    A, bias, centre, mask = regions
    features = None if no_inject else policy.region_features(
        A.float(), bias.float(), centre.float(), mask)
    gate = torch.ones(state.shape[0], device=state.device)
    endpoints = state[:, 0], state[:, -1]
    draws = iter(model_noise) if model_noise is not None else None

    def next_noise(shape):
        if draws is None:
            return torch.randn(shape, device=state.device, dtype=state.dtype)
        return next(draws)

    def decode(latent):
        return gauge_forward_torch(centre + LATENT_NOISE_SCALE * latent, centre,
                                   A, bias, mask, CONSTRAINED_LAMBDA)

    clean_estimates = []
    plan = sampler.timesteps[2:]
    for pos, t in enumerate(plan):
        state = pin_endpoints(state, *endpoints)
        x = decode(state)
        ts = torch.full((state.shape[0],), int(t), dtype=torch.long, device=state.device)
        if no_inject:
            eps = policy(sample=x.float(), timestep=ts, obs_cond=obs, side=False).double()
        else:
            eps = policy(sample=x.float(), timestep=ts, obs_cond=obs, polygon_features=features,
                         polygon_gate=gate).double()
        alpha = sampler.alphas_cumprod[t]
        clean = (state - np.sqrt(1.0 - alpha) * eps) / np.sqrt(alpha)
        clean_estimates.append(pin_endpoints(decode(clean), start, goal))
        if pos + 1 == len(plan):
            return clean_estimates[-1], clean_estimates[:-1]
        nxt = plan[pos + 1]
        alpha_next = sampler.alphas_cumprod[nxt]
        if nxt == t - 1:
            # Deployment's consecutive-step posterior, with the deployment noise.
            beta = sampler.betas[t]
            state = (np.sqrt(alpha_next) * beta * clean +
                     np.sqrt(1.0 - beta) * (1.0 - alpha_next) * state) / (1.0 - alpha)
            scale = sampler._constrained_scale(pos, len(plan))
            if scale > 0.0:
                variance = beta * (1.0 - alpha_next) / (1.0 - alpha)
                state = state + scale * np.sqrt(variance) * next_noise(state.shape)
        else:
            state = np.sqrt(alpha_next) * clean + np.sqrt(1.0 - alpha_next) * eps
            scale = sampler._constrained_scale(pos, len(plan))
            if scale > 0.0:
                state = state + scale * np.sqrt(max(0.0, 1.0 - alpha_next)) * next_noise(state.shape)
    raise RuntimeError("no constrained steps")


def verify_deployment(sampler, sample, scenario, seed, noise_sequence=None):
    """Check that the differentiable rollout reproduces `GaugeSampler.sample`.

    A noise sequence drives the sampler's constrained draws, so the rollout must
    replay the very same realisation. The guidance phase stays deterministic, and
    the fixed region provider skips the search that built the regions.
    """
    image, start, goal = tensors([sample], sampler.device)
    state, regions, _ = scenario
    torch_noise = None
    if noise_sequence is not None:
        torch_noise = [torch.as_tensor(x, device=sampler.device, dtype=torch.float64)
                       for x in noise_sequence]
    with torch.no_grad():
        obs = sampler.policy.encode_obs(image, start, goal)
        traj, _ = student_rollout(sampler, obs, torch.as_tensor(state, device=sampler.device),
                                  start, goal, stack_regions([scenario], sampler.device),
                                  no_inject=not sampler.side_branch, model_noise=torch_noise)
        ref = sampler.sample(image=image, start=start.cpu(), goal=goal.cpu(), seed=seed,
                             region_provider=lambda *_: regions,
                             noise_sequence=noise_sequence)["trajectory"]
    err = float(np.max(np.abs(traj.cpu().numpy() - ref)))
    if not np.isfinite(err) or err > 2e-4:
        raise RuntimeError(f"student rollout differs from deployment: {err:.6g}")
    print(f"deployment parity: max error {err:.3g}", flush=True)


def local_smoothness_loss(traj, target):
    """Focus on the worst local errors while allowing the teacher's own corners."""
    student_edges = traj.diff(dim=1)
    teacher_edges = target.diff(dim=1)
    student_bend = student_edges.diff(dim=1).norm(dim=-1)
    teacher_bend = teacher_edges.diff(dim=1).norm(dim=-1)
    # Focus on the worst 5% per path, above the teacher plus 2 cm tolerance.
    excess = F.relu(student_bend - teacher_bend - .02 / 5.0)
    k = max(1, ceil(.05 * excess.shape[1]))
    peaks = excess.topk(k, dim=1).values.mean()
    teacher_length = teacher_edges.norm(dim=-1)
    tangent = teacher_edges / teacher_length.clamp_min(1e-8).unsqueeze(-1)
    progress = (student_edges * tangent).sum(dim=-1)
    reliable = teacher_length >= .03 / 5.0
    backwards = torch.where(reliable, F.relu(-progress - .01 / 5.0), 0.0)
    return peaks + backwards.topk(k, dim=1).values.mean()


def train(args):
    rng = np.random.default_rng(args.seed)
    cache = CachedSamples(args.cache_dir)
    held_out = {p["map"] for p in json.loads(args.frozen_maps.read_text())}
    indices = [i for i, p in enumerate(cache.paths) if int(p.stem.split("_")[1]) not in held_out]
    teacher = make_sampler(build_policy(args.device, args.guide).requires_grad_(False),
                           args.device, args.teacher_calls, no_inject=args.no_inject,
                           constrained_noise=args.constrained_noise)
    student = make_sampler(build_policy(
        args.device, args.student_init or args.guide).requires_grad_(False),
        args.device, args.student_calls, args.student_timesteps, no_inject=args.no_inject,
        constrained_noise=args.constrained_noise)
    if args.student_init is not None:
        base = student.policy.base.state_dict()
        if any(not torch.equal(base[k], v) for k, v in teacher.policy.base.state_dict().items()):
            raise ValueError("student checkpoint must share the frozen guide weights with the teacher")
    order = rng.permutation(indices)
    remaining = len(order) - args.skip_candidates
    steps = None if args.full_pass else (args.steps or 30)
    if remaining <= 0 or (steps is not None and remaining < steps * args.batch_size):
        raise ValueError(f"not enough remaining candidates for the requested updates: {remaining}")
    # Keep the dataset order and per-case seed stream identical across stages.
    rng.integers(2**32, size=args.skip_candidates)
    if args.no_inject:
        side = [*student.policy.base.parameters()]
    else:
        side = [*student.policy.polygon_encoder.parameters(), *student.policy.film.parameters()]
    for parameter in side:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(side, lr=args.lr, weight_decay=1e-6)
    adapter = make_iris_adapter(device="cpu")
    reject = Counter()
    history = []
    consumed = args.skip_candidates
    accepted = 0
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"teacher={args.teacher_calls} student={student.timesteps[2:]} eligible={len(indices)} "
          f"skip={args.skip_candidates} max_updates={steps or ceil(remaining / args.batch_size)} "
          f"full_pass={args.full_pass} student_init={args.student_init}", flush=True)

    def prepared_batches():
        nonlocal consumed
        batch = []
        checked = False
        for i in order[args.skip_candidates:]:
            sample = cache[int(i)]
            seed = int(rng.integers(2**32))
            consumed += 1
            try:
                scenario = trace_scenario(sample, seed, teacher, adapter, args.inflation)
            except RejectedScenario as exc:
                reject[str(exc)] += 1
                continue
            if not checked:
                noise_sequence = None
                if args.constrained_noise > 0.0:
                    shape = np.asarray(scenario[0]).shape
                    noise_rng = np.random.default_rng(seed)
                    noise_sequence = [noise_rng.standard_normal(shape)
                                      for _ in range(len(student.timesteps[2:]))]
                verify_deployment(student, sample, scenario, seed, noise_sequence)
                checked = True
            batch.append((sample, scenario))
            if len(batch) == args.batch_size:
                yield batch
                batch = []
        if batch and args.full_pass:
            yield batch

    def training_summary():
        return {"teacher_calls": args.teacher_calls, "student_calls": args.student_calls,
                "student_timesteps": student.timesteps[2:], "rejected": dict(reject),
                "seed": args.seed, "batch_size": args.batch_size, "lr": args.lr,
                "no_inject": args.no_inject, "constrained_noise": args.constrained_noise,
                "local_smoothness_weight": args.local_smoothness_weight,
                "student_init": str(args.student_init) if args.student_init else None,
                "full_pass": args.full_pass, "eligible_candidates": len(indices),
                "candidates_consumed": consumed, "accepted_in_run": accepted,
                "history": history}

    for batch in prepared_batches():
        samples, scenarios = zip(*batch)
        image, start, goal = tensors(samples, args.device)
        state = torch.as_tensor(np.concatenate([s[0] for s in scenarios]), device=args.device)
        target = torch.as_tensor(np.concatenate([s[2] for s in scenarios]), device=args.device)
        with torch.no_grad():
            obs = student.policy.encode_obs(image, start, goal)
        traj, intermediate = student_rollout(student, obs, state, start, goal,
                                            stack_regions(scenarios, args.device),
                                            no_inject=args.no_inject)
        clean = F.smooth_l1_loss(traj, target, beta=.02)
        consistency = F.smooth_l1_loss(torch.stack(intermediate), target.expand(
            len(intermediate), *target.shape), beta=.02)
        bend = F.l1_loss(traj.diff(n=2, dim=1), target.diff(n=2, dim=1))
        field = torch.as_tensor(np.stack([occupancy_clearance(s.blocked) for s in samples]),
                                device=args.device, dtype=torch.float32).unsqueeze(1)
        clearance = clearance_loss(traj, field)
        loss = clean + .1 * consistency + .1 * bend + .05 * clearance
        local = traj.new_zeros(())
        if args.local_smoothness_weight:
            local = local_smoothness_loss(traj, target)
            loss = loss + args.local_smoothness_weight * local
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite constrained trajectory loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(side, 1.0, error_if_nonfinite=True)
        optimizer.step()
        accepted += len(batch)
        row = dict(step=len(history) + 1, loss=loss.item(), clean=clean.item(),
                   consistency=consistency.item(), crease=bend.item(), clearance=clearance.item(),
                   grad=grad.item(), local_smoothness=local.item(), rejected=sum(reject.values()),
                   candidates_consumed=consumed, accepted=accepted)
        history.append(row)
        if row["step"] == 1 or row["step"] % 10 == 0 or row["step"] == steps:
            print(row, flush=True)
        if args.save_every and row["step"] % args.save_every == 0 and row["step"] != steps:
            filename = f"checkpoint_{row['step']:04d}.pt" if args.keep_snapshots else "latest.pt"
            checkpoint = args.out / filename
            staging = checkpoint.with_suffix(".pt.tmp")
            torch.save({"state_dict": {k: v.cpu() for k, v in student.policy.state_dict().items()},
                        "training": training_summary()}, staging)
            staging.replace(checkpoint)
            print(f"checkpoint saved at update {row['step']}, candidates={consumed} -> {filename}", flush=True)
        if row["step"] == steps:
            break
    if not history or (steps is not None and len(history) < steps):
        raise RuntimeError(f"only {len(history)} complete batches; rejected: {dict(reject)}")
    if args.full_pass and consumed != len(indices):
        raise RuntimeError("the full pass did not visit every remaining candidate")
    staging = args.out / "full_state.pt.tmp"
    torch.save({k: v.cpu() for k, v in student.policy.state_dict().items()}, staging)
    staging.replace(args.out / "full_state.pt")
    (args.out / "train.json").write_text(json.dumps(training_summary(), indent=2), encoding="utf-8")
    print(f"training done: {len(history)} updates, {accepted} trained, {sum(reject.values())} rejected",
          flush=True)


def metrics(traj, sample, regions):
    physical = traj[0] * 5.0
    segments = np.diff(physical, axis=0)
    counts = np.maximum(1, np.ceil(np.linalg.norm(segments, axis=1) / (RES / 2))).astype(int)
    dense = np.concatenate([p + np.arange(n)[:, None] / n * v
                            for p, n, v in zip(physical, counts, segments)] + [physical[-1:]])
    A, bias, centre, mask = regions
    return dict(ade=float(np.linalg.norm(to_m(traj[0]) - to_m(sample.gt_trajectory), axis=1).mean()),
                crease=crease(to_m(traj[0])), walls=wall_hits(sample.blocked, dense),
                inside=float(np.mean(gauge_values(traj, centre, A, bias, mask) < 1.0)))


def local_metrics(traj):
    segments = np.diff(traj[0] * 5.0, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    adjacent = lengths[:-1] * lengths[1:]
    dot = np.einsum("ij,ij->i", segments[:-1], segments[1:])
    turns = (lengths[:-1] >= .03) & (lengths[1:] >= .03) & (dot < -.5 * adjacent)
    return dict(peak_crease=float(np.linalg.norm(np.diff(segments, axis=0), axis=1).max()),
                sharp_turns=int(turns.sum()))


def evaluate(args):
    initial = build_policy(args.device, args.guide)
    teacher = make_sampler(initial, args.device, args.teacher_calls, no_inject=args.no_inject,
                           constrained_noise=args.constrained_noise)
    baseline = initial if args.student_init is None else build_policy(args.device, args.student_init)
    before = make_sampler(baseline, args.device, args.student_calls, args.student_timesteps,
                          no_inject=args.no_inject, constrained_noise=args.constrained_noise)
    after = make_sampler(build_policy(args.device, args.checkpoint), args.device,
                         args.student_calls, args.student_timesteps,
                         no_inject=args.no_inject, constrained_noise=args.constrained_noise)
    comparisons = {"before": before, "after": after}
    if args.reference_checkpoint is not None:
        reference = (baseline if args.reference_checkpoint == args.student_init
                     else build_policy(args.device, args.reference_checkpoint))
        comparisons["reference"] = make_sampler(reference, args.device, args.reference_calls,
                                                no_inject=args.no_inject,
                                                constrained_noise=args.constrained_noise)
    dataset = MazeDataset()
    adapter = make_iris_adapter(device="cpu")
    rows = []
    rejected = Counter()
    for item in json.loads(args.frozen_maps.read_text()):
        sample = build_gauge_sample(item["map"], item["traj"], dataset=dataset, adapter=adapter,
                                    device=args.device)
        image, start, goal = tensors([sample], args.device)
        for seed in SEEDS:
            try:
                state, regions, target = trace_scenario(sample, seed, teacher, adapter, args.inflation)
            except RejectedScenario as exc:
                rejected[str(exc)] += 1
                rows.append(dict(**item, seed=seed, rejected=str(exc)))
                continue
            row = dict(**item, seed=seed, teacher={**metrics(target, sample, regions), **local_metrics(target)})
            for name, sampler in comparisons.items():
                result = sampler.sample(image=image, start=start.cpu(), goal=goal.cpu(), seed=seed,
                                        region_provider=lambda *_: regions)
                row[name] = {**metrics(result["trajectory"], sample, regions),
                             **local_metrics(result["trajectory"])}
            rows.append(row)
        print(f"evaluated map {item['map']}", flush=True)
    successful = [r for r in rows if "teacher" in r]
    if not successful:
        raise RuntimeError(f"no valid search-conditioned holdout cases: {dict(rejected)}")
    summary = {name: dict(ade=float(np.mean([r[name]["ade"] for r in successful])),
                          crease=float(np.mean([r[name]["crease"] for r in successful])),
                          wall_free=sum(r[name]["walls"] == 0 for r in successful),
                          inside_min=min(r[name]["inside"] for r in successful),
                          peak_crease_p95=float(np.percentile([r[name]["peak_crease"] for r in successful], 95)),
                          sharp_turns=sum(r[name]["sharp_turns"] for r in successful))
               for name in ("teacher", *comparisons)}
    report = dict(total=len(rows), compared=len(successful), rejected=dict(rejected),
                  calls={"teacher": args.teacher_calls, "before": args.student_calls,
                         "after": args.student_calls,
                         **({"reference": args.reference_calls} if "reference" in comparisons else {})},
                  no_inject=args.no_inject, constrained_noise=args.constrained_noise,
                  student_timesteps=after.timesteps[2:], summary=summary, rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "rows"}, flush=True)


def main():
    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    trainer.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    trainer.add_argument("--skip-candidates", type=int, default=0,
                         help="skip previously consumed entries in the shuffled cache")
    duration = trainer.add_mutually_exclusive_group()
    duration.add_argument("--steps", type=int, help="optimizer updates (default 30)")
    duration.add_argument("--full-pass", action="store_true",
                          help="visit every remaining candidate, including a final partial batch")
    trainer.add_argument("--save-every", type=int, default=0,
                         help="write an atomic latest checkpoint every N updates")
    trainer.add_argument("--keep-snapshots", action="store_true",
                         help="retain each periodic checkpoint by update number")
    trainer.add_argument("--batch-size", type=int, default=2)
    trainer.add_argument("--seed", type=int, default=0)
    trainer.add_argument("--lr", type=float, default=1e-4)
    trainer.add_argument("--local-smoothness-weight", type=float, default=0,
                         help="weight for teacher-relative worst bends and backtracking")
    evaluator = commands.add_parser("eval")
    evaluator.add_argument("--checkpoint", type=Path, required=True)
    evaluator.add_argument("--reference-checkpoint", type=Path)
    evaluator.add_argument("--reference-calls", type=int, default=4)
    for command in (trainer, evaluator):
        command.add_argument("--student-init", type=Path,
                             help="warm-start checkpoint, also the before-training baseline for eval")
        command.add_argument("--student-calls", type=int, default=4)
        command.add_argument("--student-timesteps", type=int, nargs="+",
                             help="explicit descending constrained timetable")
        command.add_argument("--device", default="cuda")
        command.add_argument("--guide", type=Path, default=GUIDE)
        command.add_argument("--teacher-calls", type=int, default=80)
        command.add_argument("--frozen-maps", type=Path, default=FROZEN)
        command.add_argument("--inflation", type=int, default=3)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--no-inject", action="store_true",
                             help="run and train/evaluate the no-inject policy (gate 0, base only)")
        command.add_argument("--constrained-noise", type=float, default=0.0,
                             help="per-step posterior noise scale used by teacher and student")
    args = parser.parse_args()
    if args.command == "train":
        if (args.batch_size < 1 or (args.steps is not None and args.steps < 1)
                or min(args.skip_candidates, args.save_every) < 0):
            parser.error("steps and batch-size must be positive; skip-candidates and save-every must be nonnegative")
        if not np.isfinite(args.local_smoothness_weight) or args.local_smoothness_weight < 0:
            parser.error("local-smoothness-weight must be finite and nonnegative")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
