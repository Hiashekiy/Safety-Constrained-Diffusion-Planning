"""Progressive distillation for one phase: student one call = teacher several calls.

    & $py scripts\\distill_gauge.py --stage guidance --teacher-steps 20 --student-steps 10 \\
        --teacher outputs\\gauge_train_200maps\\gauge_side_branch.pt \\
        --cache-dir outputs\\sample_cache_160c --steps 4000 --out outputs\\distill_g10

Both phases share the base U-Net; --stage only decides the frame. "guidance" runs
in physical space with the Gauge map off (lambda = +inf, side branch bypassed),
"constrained" runs on the region-relative latent u with lambda = 1. The teacher is
a frozen snapshot; the student starts from the same weights. Every parameter is
trainable, the base with a smaller learning rate than the side branch.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data.sample_cache import CachedSamples
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.gauge.mapping import forward_map, inverse_map
from safety_diffusion.gauge.schedule import CONSTRAINED_LAMBDA, LATENT_NOISE_SCALE
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training.noise_step import gauge_forward_torch
from safety_diffusion.training.train import collate_samples

BASE = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
STATE_CLIP = 20.0            # u-space bound; the sampler never leaves this range either


def phase_plan(stage: str, calls: int) -> list[int]:
    span = list(range(99, 79, -1)) if stage == "guidance" else list(range(79, -1, -1))
    end = 80 if stage == "guidance" else 0
    if calls >= len(span):
        return span
    picked = sorted({int(round(v)) for v in np.linspace(0, len(span) - 1, calls)})
    while len(picked) < calls:
        for i in range(len(span) - 1, -1, -1):
            if i not in picked:
                picked = sorted(picked + [i])
                break
    plan = [span[i] for i in picked[:calls]]
    plan[-1] = end
    return plan


def ddim_step(state, eps, alpha_to, alpha_from):
    x0 = (state - np.sqrt(1.0 - alpha_from) * eps) / np.sqrt(alpha_from)
    return np.sqrt(alpha_to) * x0 + np.sqrt(1.0 - alpha_to) * eps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("guidance", "constrained"), required=True)
    ap.add_argument("--teacher", type=Path, default=None,
                    help="side-branch file; ignored when --init is given")
    ap.add_argument("--init", type=Path, default=None,
                    help="full state dict (base + side) to start from; the teacher is a "
                         "frozen copy of exactly these weights")
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--teacher-steps", type=int, required=True)
    ap.add_argument("--student-steps", type=int, required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr-base", type=float, default=1e-5)
    ap.add_argument("--lr-side", type=float, default=1e-4)
    ap.add_argument("--lambda-crease", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    alphas = diffusion_schedule()["alphas_cumprod"]
    cache = CachedSamples(args.cache_dir)
    usable = [i for i in range(len(cache)) if cache[i].sample_valid]
    teacher_plan = phase_plan(args.stage, args.teacher_steps)
    student_plan = phase_plan(args.stage, args.student_steps)
    pairs = list(zip(student_plan[:-1], student_plan[1:]))
    print("stage=%s  teacher %d calls %s  student %d calls %s  samples %d  pairs %s"
          % (args.stage, args.teacher_steps, teacher_plan, args.student_steps, student_plan,
             len(usable), pairs), flush=True)

    policy = GaugeDiPPERPolicy.from_checkpoint(BASE, device=args.device)
    policy.eval()
    if args.init is not None:
        payload = torch.load(args.init, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        policy.load_state_dict(state, strict=True)
        print("initialised from full state %s" % args.init, flush=True)
    elif args.teacher is not None:
        policy.load_side_branch(args.teacher)
    policy.to(args.device)
    # Construct fresh FiLM hooks so they close over the teacher, not the student.
    teacher = GaugeDiPPERPolicy.from_checkpoint(BASE, device=args.device).to(args.device)
    teacher.load_state_dict(policy.state_dict(), strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    for p in policy.parameters():
        p.requires_grad_(True)
    side = [p for m in (policy.polygon_encoder, policy.film) for p in m.parameters()]
    side_ids = {id(p) for p in side}
    optimizer = torch.optim.AdamW(
        [{"params": side, "lr": args.lr_side},
         {"params": [p for p in policy.parameters() if id(p) not in side_ids], "lr": args.lr_base}],
        weight_decay=1e-6)

    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    skipped = 0
    started = time.time()
    for step in range(1, args.steps + 1):
        picks = rng.choice(len(usable), size=min(args.batch_size, len(usable)), replace=False)
        batch = collate_samples([cache[usable[int(i)]] for i in picks])
        gt = torch.as_tensor(batch["gt"], dtype=torch.float64, device=args.device)
        A = torch.as_tensor(batch["A"], dtype=torch.float64, device=args.device)
        bias = torch.as_tensor(batch["bias"], dtype=torch.float64, device=args.device)
        centre = torch.as_tensor(batch["centre"], dtype=torch.float64, device=args.device)
        mask = torch.as_tensor(batch["mask"], dtype=torch.bool, device=args.device)
        image = torch.as_tensor(batch["occupancy"], device=args.device).permute(0, 3, 1, 2)
        start = torch.as_tensor(batch["start"], dtype=torch.float32, device=args.device)
        goal = torch.as_tensor(batch["goal"], dtype=torch.float32, device=args.device)

        t, t_next = pairs[int(rng.integers(len(pairs)))]
        eps_draw = rng.standard_normal(tuple(gt.shape))
        alpha_t = float(alphas[t])

        centre_np = batch["centre"]

        def to_state(vec):                       # frame -> network input (numpy)
            if args.stage == "guidance":
                return vec
            return forward_map(centre_np + LATENT_NOISE_SCALE * vec, centre_np,
                               batch["A"], batch["bias"], CONSTRAINED_LAMBDA, batch["mask"])

        if args.stage == "guidance":
            state0 = gt.detach().cpu().numpy()
        else:
            with torch.no_grad():
                z0_np, _ = inverse_map(gt.cpu().numpy(), centre.cpu().numpy(), A.cpu().numpy(),
                                       bias.cpu().numpy(), CONSTRAINED_LAMBDA, mask.cpu().numpy(),
                                       strict=False)
            state0 = (z0_np - centre.cpu().numpy()) / LATENT_NOISE_SCALE
        state_t = np.sqrt(alpha_t) * state0 + np.sqrt(1.0 - alpha_t) * eps_draw

        def predict(model, state, timestep):
            x = to_state(state)
            xt = torch.as_tensor(x, dtype=torch.float32, device=args.device)
            ts = torch.full((xt.shape[0],), int(timestep), dtype=torch.long, device=args.device)
            with torch.no_grad():
                cond = model.encode_obs(image, start, goal)
                if args.stage == "guidance":
                    eps = model(sample=xt, timestep=ts, obs_cond=cond, side=False)
                else:
                    feats = model.region_features(A.float(), bias.float(), centre.float(), mask)
                    eps = model(sample=xt, timestep=ts, obs_cond=cond, polygon_features=feats,
                                polygon_gate=torch.ones(xt.shape[0], device=args.device))
            return eps.detach().cpu().numpy().astype(np.float64)

        # teacher roll from t to t_next along its own plan
        chain = [s for s in teacher_plan if t_next < s <= t]
        if not chain or chain[-1] != t_next:
            chain = chain + [t_next]
        state = np.clip(state_t, -STATE_CLIP, STATE_CLIP)
        prev = t
        for nxt in chain:
            eps = predict(teacher, state, prev)
            state = np.clip(ddim_step(state, eps, float(alphas[nxt]), float(alphas[prev])),
                            -STATE_CLIP, STATE_CLIP)
            prev = nxt
        target = state

        # student: one call at t, then one deterministic jump to t_next
        xt = torch.as_tensor(to_state(state_t), dtype=torch.float32, device=args.device)
        ts = torch.full((xt.shape[0],), int(t), dtype=torch.long, device=args.device)
        cond = policy.encode_obs(image, start, goal)
        if args.stage == "guidance":
            eps_hat = policy(sample=xt, timestep=ts, obs_cond=cond, side=False)
        else:
            feats = policy.region_features(A.float(), bias.float(), centre.float(), mask)
            eps_hat = policy(sample=xt, timestep=ts, obs_cond=cond, polygon_features=feats,
                             polygon_gate=torch.ones(xt.shape[0], device=args.device))
        state_in = torch.as_tensor(state_t, dtype=torch.float64, device=args.device)
        x0_hat = (state_in - torch.sqrt(torch.tensor(1.0 - alpha_t, dtype=torch.float64,
                                                     device=args.device)) * eps_hat.double()) \
            / torch.sqrt(torch.tensor(alpha_t, dtype=torch.float64, device=args.device))
        a_next = float(alphas[t_next])
        pred = torch.sqrt(torch.tensor(a_next, dtype=torch.float64, device=args.device)) * x0_hat \
            + torch.sqrt(torch.tensor(1.0 - a_next, dtype=torch.float64, device=args.device)) * eps_hat.double()
        target_t = torch.as_tensor(target, dtype=torch.float64, device=args.device)

        if args.debug:
            print("DEBUG gt", tuple(gt.shape), "state0", np.shape(state0), "state_t", np.shape(state_t),
                  "eps_hat", tuple(eps_hat.shape), "pred", tuple(pred.shape),
                  "target", np.shape(target), "centre", tuple(centre.shape),
                  "A", tuple(A.shape), "mask", tuple(mask.shape), flush=True)
        if args.stage == "guidance":
            traj_pred, traj_true = pred, target_t
        else:
            traj_pred = gauge_forward_torch(centre + LATENT_NOISE_SCALE * pred,
                                            centre, A, bias, mask, CONSTRAINED_LAMBDA)
            traj_true = gauge_forward_torch(centre + LATENT_NOISE_SCALE * target_t,
                                            centre, A, bias, mask, CONSTRAINED_LAMBDA)
        loss_traj = (traj_pred - traj_true).abs().mean()
        d2p = traj_pred[:, 2:] - 2 * traj_pred[:, 1:-1] + traj_pred[:, :-2]
        d2t = traj_true[:, 2:] - 2 * traj_true[:, 1:-1] + traj_true[:, :-2]
        loss_crease = (d2p - d2t).abs().mean()
        loss = loss_traj + args.lambda_crease * loss_crease
        if not torch.isfinite(loss):
            if args.debug:
                print(f"  step {step}: nonfinite loss at t={t}", flush=True)
            skipped += 1
            continue

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in policy.parameters() if p.grad is not None]
        if any(not torch.isfinite(g).all() for g in grads):
            if args.debug:
                print(f"  step {step}: nonfinite gradients at t={t}, loss={loss.item():.6g}", flush=True)
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        grad = float(torch.sqrt(sum((g ** 2).sum() for g in grads)))
        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        history.append({"step": step, "loss": float(loss.detach()), "traj": float(loss_traj.detach()),
                        "crease": float(loss_crease.detach()), "grad": grad, "t": int(t)})
        if step % args.log_every == 0 or step == 1:
            recent = history[-args.log_every:]
            print("  step %5d/%d  loss %.5f (traj %.5f crease %.5f)  grad %.4f  %.0fs"
                  % (step, args.steps, float(np.mean([h["loss"] for h in recent])),
                     float(np.mean([h["traj"] for h in recent])),
                     float(np.mean([h["crease"] for h in recent])), grad, time.time() - started),
                  flush=True)
            policy.save_side_branch(args.out / "gauge_side_branch.pt")
            torch.save({k: v.detach().cpu() for k, v in policy.state_dict().items()},
                       args.out / "full_state.pt")
    policy.save_side_branch(args.out / "gauge_side_branch.pt")
    torch.save({k: v.detach().cpu() for k, v in policy.state_dict().items()}, args.out / "full_state.pt")
    (args.out / "distill_summary.json").write_text(json.dumps(
        {"stage": args.stage, "teacher": str(args.teacher), "teacher_steps": args.teacher_steps,
         "student_steps": args.student_steps, "steps": args.steps, "lr_base": args.lr_base,
         "lr_side": args.lr_side, "lambda_crease": args.lambda_crease,
         "teacher_plan": teacher_plan, "student_plan": student_plan,
         "skipped_nonfinite": skipped, "history": history},
        indent=2), encoding="utf-8")
    if not history:
        print("no finite optimizer updates ->", args.out, flush=True)
        return 1
    print("done ->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
