"""Run the constrained pipeline on the pairs where the official model collides.

Reads `baseline_collisions.jsonl`, keeps the rows with `collides` true and
re-samples exactly those pairs with the Gauge sampler (switching at t = 80,
seed 0, the checkpoint given on the command line). One JSON line per pair goes
to `gauge_on_collisions.jsonl`, so the two files can be joined on (mid, traj).

    $env:PYTHONPATH="src"; & $py scripts\audit_gauge_on_collisions.py --limit 5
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

from safety_diffusion.data.sample_cache import CachedSamples, sample_path
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule, gauge_values
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
SIDE = ROOT / "outputs/gauge_train_160c_s0p1/gauge_side_branch.pt"
ROWS_NAME = "gauge_on_collisions.jsonl"


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * 5.0


def segment_hits(blocked: np.ndarray, metres_shifted: np.ndarray) -> int:
    total = 0
    for i in range(metres_shifted.shape[0] - 1):
        a = metres_shifted[i]
        b = metres_shifted[i + 1]
        n = max(int(np.ceil(float(np.linalg.norm(b - a)) / 0.01)), 1)
        pts = a[None, :] + (b - a)[None, :] * np.linspace(0.0, 1.0, n + 1)[:, None]
        total += int(wall_hits(blocked, pts))
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    parser.add_argument("--audit-dir", type=Path, default=ROOT / "outputs/collision_audit")
    parser.add_argument("--side-checkpoint", type=Path, default=SIDE)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    baseline_rows = [json.loads(l) for l in
                     (args.audit_dir / "baseline_collisions.jsonl").read_text(encoding="utf-8").splitlines()
                     if l.strip()]
    pairs = [(int(r["mid"]), int(r["traj"])) for r in baseline_rows if r.get("collides")]
    if args.limit is not None:
        pairs = pairs[:args.limit]
    print("pairs where the official model collides: %d" % len(pairs), flush=True)

    rows_path = args.audit_dir / ROWS_NAME
    done = set()
    if rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done.add((int(row["mid"]), int(row["traj"])))
    pairs = [p for p in pairs if p not in done]

    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=args.device)
    policy.eval()
    policy.load_side_branch(args.side_checkpoint)
    policy.to(args.device)
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark")

    started = time.time()
    still = 0
    with rows_path.open("a", encoding="utf-8") as handle:
        for n, (mid, k) in enumerate(pairs, start=1):
            sample = CachedSamples(args.cache_dir)[args.cache_dir and 0] if False else None
            from safety_diffusion.data.gauge_dataset import load_sample
            sample = load_sample(sample_path(args.cache_dir, mid, k))
            regions = (sample.A[None], sample.bias[None], sample.centre[None], sample.mask[None])
            image = torch.as_tensor(np.asarray(sample.occupancy).transpose(2, 0, 1)).unsqueeze(0).float()
            start = torch.tensor(np.asarray(sample.start)[None], dtype=torch.float32)
            goal = torch.tensor(np.asarray(sample.goal)[None], dtype=torch.float32)
            begin = time.time()
            result = sampler.sample(image=image, start=start, goal=goal,
                                    region_provider=lambda g, dev: regions,
                                    seed=args.seed, mode="gauge")
            traj = np.asarray(result["trajectory"][0], dtype=np.float64)
            valid = bool(np.all(np.isfinite(traj)))
            if valid:
                metres = to_metres(traj) - 5.0
                points = int(wall_hits(sample.blocked, metres))
                segs = segment_hits(sample.blocked, metres)
                g = gauge_values(traj, sample.centre, sample.A, sample.bias, sample.mask)
                row = {"mid": mid, "traj": k, "seed": args.seed,
                       "ade_m": float(np.linalg.norm(to_metres(traj) - to_metres(sample.gt_trajectory), axis=1).mean()),
                       "wall_hits_points": points, "wall_hits_segments": segs,
                       "inside_fraction": float((g < 1.0).mean()), "gauge_max": float(g.max()),
                       "valid": True, "collides": bool(points > 0 or segs > 0),
                       "elapsed_s": round(time.time() - begin, 3)}
            else:
                row = {"mid": mid, "traj": k, "seed": args.seed, "valid": False, "collides": None,
                       "elapsed_s": round(time.time() - begin, 3)}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if row.get("collides"):
                still += 1
            if n % 20 == 0:
                print("%d/%d  still colliding %d  %.2f s/sample"
                      % (n, len(pairs), still, (time.time() - started) / n), flush=True)

    rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    valid = [r for r in rows if r.get("valid")]
    coll = [r for r in valid if r["collides"]]
    print("gauge on %d pairs: still colliding %d (%.1f%%), invalid %d"
          % (len(valid), len(coll), 100.0 * len(coll) / max(len(valid), 1),
             sum(1 for r in rows if not r.get("valid"))), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
