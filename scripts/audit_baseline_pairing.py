"""Audit the official model for wall collisions over the whole pairing table.

The cache audit covers the 3252 pairs that survive the region build. This script
covers all 5000 rows of `data/traj_map_pairing.csv`: it needs only the map and
the trajectory, so it skips Neural-IRIS entirely and runs the plain DiPPeR loop
on every pair. Rows keep the same schema as `baseline_collisions.jsonl` plus
`status` and `trajectory_points`.

    $env:PYTHONPATH="src"; & $py scripts\audit_baseline_pairing.py --limit 8
    $env:PYTHONPATH="src"; & $py scripts\audit_baseline_pairing.py --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
PAIRING_CSV = ROOT / "data" / "traj_map_pairing.csv"
WINDOW = 160
ROWS_NAME = "pairing_baseline_collisions.jsonl"


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * 5.0


def segment_hits(blocked: np.ndarray, metres_shifted: np.ndarray) -> tuple[int, int | None]:
    total = 0
    first = None
    for i in range(metres_shifted.shape[0] - 1):
        a = metres_shifted[i]
        b = metres_shifted[i + 1]
        n = max(int(np.ceil(float(np.linalg.norm(b - a)) / 0.01)), 1)
        pts = a[None, :] + (b - a)[None, :] * np.linspace(0.0, 1.0, n + 1)[:, None]
        hit = int(wall_hits(blocked, pts))
        if hit and first is None:
            first = i
        total += hit
    return total, first


def resample_polyline(points: np.ndarray, count: int) -> np.ndarray:
    """Densify a polyline to count points by arc length, keeping its geometry."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.repeat(pts[-1:], count, axis=0)
    steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = steps.sum()
    if total <= 0.0:
        return np.repeat(pts[-1:], count, axis=0)
    knots = np.concatenate([[0.0], np.cumsum(steps)]) / total
    targets = np.linspace(0.0, 1.0, count)
    return np.stack([np.interp(targets, knots, pts[:, 0]), np.interp(targets, knots, pts[:, 1])], axis=1)


def read_pairs(limit: int | None) -> list[dict]:
    rows: list[dict] = []
    with PAIRING_CSV.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/collision_audit")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / ROWS_NAME
    done: dict[tuple[int, int], dict] = {}
    if args.resume and rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[(int(row["mid"]), int(row["traj"]))] = row

    pairs = read_pairs(args.limit)
    todo = [r for r in pairs if not args.resume or (int(r["map_in_name"]), int(r["traj_index"])) not in done]
    print("pairing rows %d  to audit %d  done %d" % (len(pairs), len(todo), len(done)), flush=True)

    dataset = MazeDataset()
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
            built = []
            for row in chunk:
                mid = int(row["map_in_name"])
                k = int(row["traj_index"])
                blocked, traj_m, pair = dataset.sample(mid, k)
                map_used = int(pair[0])
                window = traj_m[:WINDOW]
                gt_m = window + 0.5 * 10.0
                gt_unit = gt_m / 5.0 - 1.0
                densified = bool(gt_unit.shape[0] < WINDOW)
                gt_padded = resample_polyline(gt_unit, WINDOW) if densified else gt_unit
                built.append((row, blocked, gt_unit, gt_padded, map_used, int(pair[2]), pair[3]))
            image = torch.as_tensor(np.stack([dataset.condition_image(b[4]).transpose(2, 0, 1)
                                              for b in built]), dtype=torch.float32)
            start_np = np.stack([b[3][0] for b in built]).astype(np.float32)
            goal_np = np.stack([b[3][-1] for b in built]).astype(np.float32)
            begin = time.time()
            result = sampler.sample(image=image, start=torch.as_tensor(start_np),
                                    goal=torch.as_tensor(goal_np), seed=args.seed, mode="baseline")
            trajectories = np.asarray(result["trajectory"], dtype=np.float64)
            elapsed = time.time() - begin
            for i, (row, blocked, gt_unit, gt_padded, map_used, used_hits, status) in enumerate(built):
                traj = trajectories[i]
                mid = int(row["map_in_name"])
                k = int(row["traj_index"])
                if not np.all(np.isfinite(traj)):
                    out = {"mid": mid, "traj": k, "seed": args.seed, "valid": False, "collides": None}
                else:
                    metres = to_metres(traj) - 5.0
                    points = int(wall_hits(blocked, metres))
                    segs, first = segment_hits(blocked, metres)
                    n = gt_unit.shape[0]
                    out = {
                        "mid": mid, "traj": k, "seed": args.seed,
                        "status": status, "map_used": map_used,
                        "trajectory_points": int(len(dataset.sample(mid, k)[1])) if False else n,
                        "densified": densified,
                        "ade_m": float(np.linalg.norm(to_metres(traj) - to_metres(gt_padded), axis=1).mean()),
                        "fde_m": float(np.linalg.norm(to_metres(traj[-1]) - to_metres(gt_unit[-1]))),
                        "wall_hits_points": points,
                        "wall_hits_segments": segs,
                        "first_hit_segment": first,
                        "gt_wall_hits_points": int(wall_hits(blocked, to_metres(gt_unit) - 5.0)),
                        "pairing_wall_hits": used_hits,
                        "valid": True,
                        "collides": bool(points > 0 or segs > 0),
                        "elapsed_s": round(elapsed / len(built), 3),
                    }
                handle.write(json.dumps(out, ensure_ascii=False) + "\n")
                handle.flush()
                done[(mid, k)] = out
                audited += 1
                if out.get("collides"):
                    collisions += 1
            if (start // args.batch) % 20 == 0:
                rate = audited / max(time.time() - started, 1e-9)
                print("audited %d/%d  collisions %d  %.2f/s  eta %.1f min"
                      % (audited, len(todo), collisions, rate,
                         (len(todo) - audited) / max(rate, 1e-9) / 60), flush=True)

    rows = list(done.values())
    valid = [r for r in rows if r.get("valid")]
    coll = [r for r in valid if r.get("collides")]
    summary = {
        "pairing_csv": str(PAIRING_CSV), "checkpoint": str(args.checkpoint), "seed": args.seed,
        "audited": len(valid), "invalid": len(rows) - len(valid),
        "colliding": len(coll), "collision_rate": len(coll) / max(len(valid), 1),
        "collisions": [{"mid": r["mid"], "traj": r["traj"], "status": r.get("status"),
                        "densified": r.get("densified"),
                        "wall_hits_points": r["wall_hits_points"],
                        "wall_hits_segments": r["wall_hits_segments"],
                        "ade_m": r["ade_m"]} for r in sorted(coll, key=lambda r: -r["wall_hits_segments"])],
        "total_wall_s": round(time.time() - started, 1),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (args.out / "pairing_baseline_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("done: audited %d, colliding %d (%.2f%%)" % (len(valid), len(coll), 100.0 * summary["collision_rate"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
