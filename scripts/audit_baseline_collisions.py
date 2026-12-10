"""Audit the official base model for wall collisions over the whole cached test set.

For every cached (map, trajectory) sample the plain DiPPeR loop is run with the
official checkpoint and a fixed seed, then the returned trajectory is checked
for walls twice: at its 160 points, and by sampling every polyline segment at
1 cm. One JSON line per sample is appended to `baseline_collisions.jsonl`, so
the audit can be stopped and resumed; the final summary is written to
`baseline_collisions_summary.json`.

    $env:PYTHONPATH="src"; & $py scripts\audit_baseline_collisions.py --limit 8 --batch 8
    $env:PYTHONPATH="src"; & $py scripts\audit_baseline_collisions.py --resume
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

from safety_diffusion.data.sample_cache import CachedSamples, read_meta
from safety_diffusion.data.traj_map import RES, wall_hits
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
ROWS_NAME = "baseline_collisions.jsonl"
SUMMARY_NAME = "baseline_collisions_summary.json"
SEGMENT_STEP_M = 0.01


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * 5.0


def segment_hits(blocked: np.ndarray, metres_shifted: np.ndarray) -> tuple[int, int | None]:
    """Count blocked 1 cm samples along the polyline; also return the first index."""
    total = 0
    first = None
    for i in range(metres_shifted.shape[0] - 1):
        a = metres_shifted[i]
        b = metres_shifted[i + 1]
        length = float(np.linalg.norm(b - a))
        n = max(int(np.ceil(length / SEGMENT_STEP_M)), 1)
        pts = a[None, :] + (b - a)[None, :] * np.linspace(0.0, 1.0, n + 1)[:, None]
        hit = int(wall_hits(blocked, pts))
        if hit and first is None:
            first = i
        total += hit
    return total, first


def parse_pair(path: Path) -> tuple[int, int]:
    stem = path.stem
    parts = stem.split("_")
    return int(parts[1]), int(parts[3])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/collision_audit")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="audit at most this many samples")
    parser.add_argument("--skip", type=int, default=0, help="skip this many samples first")
    parser.add_argument("--resume", action="store_true", help="skip pairs already in the jsonl")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / ROWS_NAME
    done: dict[tuple[int, int], dict] = {}
    if args.resume and rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[(int(row["mid"]), int(row["traj"]))] = row

    cache = CachedSamples(args.cache_dir)
    paths = list(cache.paths)[args.skip:]
    if args.limit is not None:
        paths = paths[:args.limit]
    todo = [p for p in paths if not args.resume or parse_pair(p) not in done]
    total_known = len(paths)
    print("cache %s  samples %d  to audit %d  already done %d"
          % (args.cache_dir, len(cache), len(todo), len(done)), flush=True)

    policy = GaugeDiPPERPolicy.from_checkpoint(args.checkpoint, device=args.device)
    policy.eval()
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark")

    started = time.time()
    audited = 0
    collisions = 0
    with rows_path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), args.batch):
            chunk = todo[start:start + args.batch]
            samples = [cache[cache.paths.index(p)] for p in chunk]
            occupancy = np.stack([np.asarray(s.occupancy).transpose(2, 0, 1) for s in samples])
            image = torch.as_tensor(occupancy, dtype=torch.float32)
            start_np = np.stack([np.asarray(s.start, dtype=np.float32) for s in samples])
            goal_np = np.stack([np.asarray(s.goal, dtype=np.float32) for s in samples])
            begin = time.time()
            result = sampler.sample(image=image,
                                    start=torch.as_tensor(start_np),
                                    goal=torch.as_tensor(goal_np),
                                    seed=args.seed, mode="baseline")
            trajectories = np.asarray(result["trajectory"], dtype=np.float64)
            elapsed = time.time() - begin
            for i, (path, sample) in enumerate(zip(chunk, samples)):
                mid, k = parse_pair(path)
                traj = trajectories[i]
                valid = bool(np.all(np.isfinite(traj)))
                if valid:
                    metres = to_metres(traj) - 5.0
                    gt_metres = to_metres(np.asarray(sample.gt_trajectory)) - 5.0
                    points = int(wall_hits(sample.blocked, metres))
                    segs, first = segment_hits(sample.blocked, metres)
                    row = {
                        "mid": mid, "traj": k, "seed": args.seed,
                        "ade_m": float(np.linalg.norm(to_metres(traj) - to_metres(sample.gt_trajectory), axis=1).mean()),
                        "fde_m": float(np.linalg.norm(to_metres(traj[-1]) - to_metres(sample.gt_trajectory[-1]))),
                        "wall_hits_points": points,
                        "wall_hits_segments": segs,
                        "first_hit_segment": first,
                        "start_error_m": float(np.linalg.norm(to_metres(traj[0]) - to_metres(sample.start))),
                        "gt_wall_hits_points": int(wall_hits(sample.blocked, gt_metres)),
                        "valid": True,
                        "collides": bool(points > 0 or segs > 0),
                        "elapsed_s": round(elapsed / len(chunk), 3),
                    }
                else:
                    row = {"mid": mid, "traj": k, "seed": args.seed, "valid": False,
                           "collides": None, "elapsed_s": round(elapsed / len(chunk), 3)}
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                done[(mid, k)] = row
                audited += 1
                if row.get("collides"):
                    collisions += 1
            if (start // args.batch) % 10 == 0:
                rate = audited / max(time.time() - started, 1e-9)
                print("audited %d/%d  collisions %d  %.2f samples/s  eta %.1f min"
                      % (audited, len(todo), collisions, rate, (len(todo) - audited) / max(rate, 1e-9) / 60),
                      flush=True)

    rows = list(done.values())
    colliding = [r for r in rows if r.get("collides")]
    summary = {
        "cache_dir": str(args.cache_dir),
        "checkpoint": str(args.checkpoint),
        "seed": args.seed,
        "audited": sum(1 for r in rows if r.get("valid")),
        "invalid": sum(1 for r in rows if not r.get("valid")),
        "colliding": len(colliding),
        "collision_rate": len(colliding) / max(sum(1 for r in rows if r.get("valid")), 1),
        "collisions": [{"mid": r["mid"], "traj": r["traj"], "wall_hits_points": r["wall_hits_points"],
                        "wall_hits_segments": r["wall_hits_segments"], "ade_m": r["ade_m"]}
                       for r in sorted(colliding, key=lambda r: -r["wall_hits_segments"])],
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "schedule": read_meta(args.cache_dir).get("schedule", {}),
        "total_wall_s": round(time.time() - started, 1),
    }
    (args.out / SUMMARY_NAME).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("done: audited %d, colliding %d (%.2f%%)"
          % (summary["audited"], summary["colliding"], 100.0 * summary["collision_rate"]), flush=True)
    print("wrote", rows_path, "and", args.out / SUMMARY_NAME, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
