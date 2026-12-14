"""Fixed evaluation harness: the ruler every distillation round is measured on.

Twenty maps of maze 200-399, four seeds each, closed loop: the convex regions are
rebuilt from the sampler's own guide, so the number reflects deployment instead of
a GT-oracle. Five metrics per run: ADE, crease (mean second difference), inside
fraction, wall hits and latency.

    & $py scripts\eval_hard.py --side-checkpoint outputs\gauge_train_200maps\gauge_side_branch.pt --guidance-steps 2 --constrained-steps 4 --out outputs\eval_hard

`--no-side` is the polygon-injection ablation: the Gauge maps, latent units,
endpoints and decode stay identical, only the FiLM injection is switched off.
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

from safety_diffusion.data import MazeDataset
from safety_diffusion.data.gauge_dataset import build_gauge_sample
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule, gauge_values
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import make_iris_adapter
from safety_diffusion.sampling.regions import (regions_from_guide, regions_from_searched_guide,
                                               regions_to_unit_box)
from safety_diffusion.training import GaugeSampler

BASE = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
MAP_IDS = list(range(200, 400, 10))          # 20 maps, fixed
TRAJ_CANDIDATES = (1, 2, 3, 0)               # first index whose 160-point window exists
SEEDS = (0, 1, 2, 3)


def to_m(p):
    return (np.asarray(p, dtype=np.float64) + 1.0) * 5.0


def crease(traj_m):
    d = np.diff(np.asarray(traj_m, dtype=np.float64), n=2, axis=0)
    return float(np.linalg.norm(d, axis=1).mean())


def dense_penetration(blocked, traj_m, step_m=0.01):
    """Segment-level safety: how deep the polyline reaches into a blocked cell.

    wall_hits only looks at the 160 stored points, so a jump between two free points can
    cross a 0.1 m wall unseen. This resamples the polyline and returns (max depth, count).
    """
    cells = np.argwhere(np.asarray(blocked) > 0)
    if cells.size == 0:
        return 0.0, 0
    centres = (cells[:, ::-1] + 0.5) * 0.1
    traj = np.asarray(traj_m, dtype=np.float64)
    seg = np.linalg.norm(np.diff(traj, axis=0), axis=1)
    per = np.maximum(1, np.ceil(seg / step_m).astype(int))
    pts = [traj[:1]]
    for i, k in enumerate(per):
        a, b = traj[i], traj[i + 1]
        t = np.arange(1, k + 1)[:, None] / k
        pts.append(a + t * (b - a))
    samples = np.vstack(pts)
    dx = np.abs(samples[:, None, 0] - centres[None, :, 0])
    dy = np.abs(samples[:, None, 1] - centres[None, :, 1])
    half = 0.05
    reach = np.maximum(dx, dy)
    inside_depth = np.where(reach < half, half - reach, 0.0)
    per_point = inside_depth.max(axis=1)
    outside = np.hypot(np.clip(dx - half, 0, None), np.clip(dy - half, 0, None)).min(axis=1)
    touching = int((per_point <= 0.0).__and__(outside <= 1e-9).sum())
    return float(per_point.max()), int((per_point > 0).sum()), touching


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side-checkpoint", type=Path, default=None,
                        help="trained Gauge side branch; omit when --full-state is given")
    parser.add_argument("--full-state", type=Path, default=None,
                        help="load every weight from this file instead of base + side branch")
    parser.add_argument("--guidance-steps", type=int, default=2)
    parser.add_argument("--constrained-steps", type=int, default=4)
    parser.add_argument("--no-side", action="store_true",
                        help="ablation: keep the Gauge maps but never inject the polygon token")
    parser.add_argument("--constrained-noise", type=float, default=0.0,
                    help="scale of the per-step posterior noise inside the constrained "
                         "phase (0 keeps it deterministic)")
    parser.add_argument("--constrained-noise-schedule",
                    choices=("constant", "ramp_up", "ramp_down"), default="constant")
    parser.add_argument("--switch-noise", type=float, default=1.0,
                    help="scale of the re-noising draw that enters the constrained "
                         "phase; 0 removes it (ablation)")
    parser.add_argument("--region-source", choices=("search", "guide"), default="search",
                        help="closed loop: search a wall-free path before fitting the regions "
                             "(default) or fit them straight on the guidance output")
    parser.add_argument("--maps", type=str, default="",
                        help="comma separated map ids; default is the frozen 20-map set")
    parser.add_argument("--seeds", type=str, default="",
                        help="comma separated seeds; default is 0,1,2,3")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "eval_hard")
    args = parser.parse_args()
    if args.side_checkpoint is None and args.full_state is None:
        parser.error("give --side-checkpoint, --full-state, or both")

    dataset = MazeDataset()
    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device=args.device)
    policy = GaugeDiPPERPolicy.from_checkpoint(BASE, device=args.device)
    policy.eval()
    if args.full_state is not None:
        payload = torch.load(args.full_state, map_location="cpu", weights_only=True)
        state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        policy.load_state_dict(state, strict=True)
    elif args.side_checkpoint is not None:
        policy.load_side_branch(args.side_checkpoint)
    policy.to(args.device)
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark",
                           guidance_steps=args.guidance_steps,
                           constrained_steps=args.constrained_steps,
                           side_branch=not args.no_side,
                           switch_noise_scale=args.switch_noise,
                           constrained_noise_scale=args.constrained_noise,
                           constrained_noise_schedule=args.constrained_noise_schedule)

    # freeze the (map, traj) pairs once so every later round uses the same rows
    frozen_path = args.out / "frozen_maps.json"
    if frozen_path.is_file():
        frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
        pairs = [(int(f["map"]), int(f["traj"])) for f in frozen]
    else:
        pairs, rejected = [], []
        for mid in MAP_IDS:
            for k in TRAJ_CANDIDATES:
                try:
                    sample = build_gauge_sample(mid, k, dataset=dataset, adapter=adapter,
                                                device=args.device)
                except Exception as exc:
                    rejected.append({"map": mid, "traj": k, "reason": f"{type(exc).__name__}"})
                    continue
                if not sample.sample_valid:
                    rejected.append({"map": mid, "traj": k, "reason": "GT outside regions"})
                    continue
                pairs.append((mid, k))
                break
        args.out.mkdir(parents=True, exist_ok=True)
        frozen_path.write_text(json.dumps([{"map": m, "traj": k} for m, k in pairs], indent=2),
                              encoding="utf-8")
        print("frozen %d (map, traj) pairs, rejected %d candidates" % (len(pairs), len(rejected)),
              flush=True)

    if args.maps:
        wanted = {int(x) for x in args.maps.split(",")}
        pairs = [p for p in pairs if p[0] in wanted]
    seeds = tuple(int(x) for x in args.seeds.split(",")) if args.seeds else SEEDS

    rows, failed = [], []
    for mid, tidx in pairs:
        sample = build_gauge_sample(mid, tidx, dataset=dataset, adapter=adapter, device=args.device)
        if not sample.sample_valid:
            failed.append({"map": mid, "traj": tidx, "reason": "GT outside regions"})
            continue
        blocked = np.asarray(sample.blocked)
        gt = to_m(sample.gt_trajectory)
        image = torch.as_tensor(sample.occupancy).permute(2, 0, 1).unsqueeze(0)
        start = torch.tensor(sample.start[None], dtype=torch.float32)
        goal = torch.tensor(sample.goal[None], dtype=torch.float32)

        def provider(guide_unit, device, blocked=blocked):
            if args.region_source == "search":
                seq, _, _ = regions_from_searched_guide(guide_unit[0], blocked, adapter)
            else:
                guide_m = np.asarray(guide_unit[0], dtype=np.float64) * 5.0
                seq, _ = regions_from_guide(guide_m, blocked, adapter,
                                            on_invalid="copy_previous")
            A, bias, centre, mask = regions_to_unit_box(seq)
            return (A[None], bias[None], centre[None], mask[None])

        for seed in seeds:
            t0 = time.perf_counter()
            try:
                res = sampler.sample(image=image, start=start, goal=goal,
                                     region_provider=provider, seed=seed)
            except Exception as exc:
                failed.append({"map": mid, "traj": tidx, "seed": seed,
                               "reason": f"{type(exc).__name__}: {str(exc)[:80]}"})
                continue
            ms = (time.perf_counter() - t0) * 1e3
            unit = np.asarray(res["trajectory"][0], dtype=np.float64)
            m = to_m(unit)
            A, bias, centre, mask = res["regions"]
            g = gauge_values(unit, centre[0], A[0], bias[0], mask[0])
            depth, dense_n, dense_touch = dense_penetration(blocked, m)
            rows.append({"map": mid, "seed": seed,
                         "ade_m": float(np.linalg.norm(m - gt, axis=1).mean()),
                         "crease_m": crease(m),
                         "inside": float((g < 1.0).mean()),
                         "walls": int(wall_hits(blocked, m - 5.0)),
                         "penetration_m": depth,
                         "dense_inside": dense_n,
                         "dense_touching": dense_touch,
                         "ms": float(ms)})

    if not rows:
        print("every sample failed")
        for s in failed[:5]:
            print(" ", s)
        return 1
    ade = np.array([r["ade_m"] for r in rows])
    cre = np.array([r["crease_m"] for r in rows])
    ins = np.array([r["inside"] for r in rows])
    wal = np.array([r["walls"] for r in rows])
    pen = np.array([r["penetration_m"] for r in rows])
    ms = np.array([r["ms"] for r in rows])
    summary = {
        "side_checkpoint": None if args.side_checkpoint is None else str(args.side_checkpoint),
        "full_state": None if args.full_state is None else str(args.full_state),
        "tag": args.tag,
        "guidance_steps": args.guidance_steps,
        "constrained_steps": args.constrained_steps,
        "side_branch": not args.no_side,
        "region_source": args.region_source,
        "switch_noise": args.switch_noise,
        "constrained_noise": args.constrained_noise,
        "constrained_noise_schedule": args.constrained_noise_schedule,
        "calls": len(sampler.timesteps),
        "n": len(rows),
        "n_failed": len(failed),
        "failed": failed,
        "ade_m_mean": float(ade.mean()), "ade_m_median": float(np.median(ade)),
        "crease_m_mean": float(cre.mean()), "crease_m_median": float(np.median(cre)),
        "inside_min": float(ins.min()), "walls_total": int(wal.sum()),
        "penetration_max_m": float(pen.max()), "penetration_mean_m": float(pen.mean()),
        "runs_with_penetration": int((pen > 0).sum()),
        "ms_median": float(np.median(ms)),
        "rows": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    arm = args.side_checkpoint.parent.name if args.side_checkpoint is not None \
        else args.full_state.parent.name
    name = args.tag or ("%s_g%d_c%d%s" % (arm, args.guidance_steps,
                                          args.constrained_steps,
                                          "" if not args.no_side else "_noside"))
    path = args.out / (name + ".json")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("%-34s calls=%-3d n=%-3d ADE %.3f / 折痕 %.3f / 落区 %.2f / 撞墙 %d / %.0f ms  -> %s"
          % (name, summary["calls"], summary["n"], summary["ade_m_mean"], summary["crease_m_mean"],
             summary["inside_min"], summary["walls_total"], summary["ms_median"], path.name), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
