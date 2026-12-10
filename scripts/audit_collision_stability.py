"""How stable is a collision under the sampling noise?

The audits run one noise draw per sample, so a pair that grazes a wall may or
may not collide depending on the draw. This script re-runs each candidate pair
with three pair-specific seeds (noise is a function of the pair, not of its
position in a batch) and records how many draws collide, which separates the
robust failures from the marginal ones.

Input: `collision_pairs.json` from the two audits (only pairs with at least 160
trajectory points, i.e. valid 160-step queries).

    $env:PYTHONPATH="src"; & $py scripts\audit_collision_stability.py --limit 10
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
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
WINDOW = 160
ROWS_NAME = "collision_stability.jsonl"


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * 5.0


def pair_seed(mid: int, traj: int, draw: int) -> int:
    return 100003 * (draw + 1) + 7919 * int(mid) + int(traj)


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
    parser.add_argument("--audit-dir", type=Path, default=ROOT / "outputs/collision_audit")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    record = json.loads((args.audit_dir / "collision_pairs.json").read_text(encoding="utf-8"))
    candidates = [p for p in record["pairs"]
                  if p.get("trajectory_points") is None or int(p["trajectory_points"]) >= WINDOW]
    if args.limit is not None:
        candidates = candidates[:args.limit]
    print("candidates with a valid 160-point query: %d" % len(candidates), flush=True)

    rows_path = args.audit_dir / ROWS_NAME
    done: dict[tuple[int, int], dict] = {}
    if rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[(int(row["mid"]), int(row["traj"]))] = row
    todo = [p for p in candidates if (int(p["mid"]), int(p["traj"])) not in done]

    dataset = MazeDataset()
    policy = GaugeDiPPERPolicy.from_checkpoint(args.checkpoint, device=args.device)
    policy.eval()
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark")

    started = time.time()
    with rows_path.open("a", encoding="utf-8") as handle:
        for n, p in enumerate(todo, start=1):
            mid, traj = int(p["mid"]), int(p["traj"])
            blocked, traj_m, pair = dataset.sample(mid, traj)
            window = traj_m[:WINDOW]
            if window.shape[0] < WINDOW:
                continue
            gt_unit = (window + 5.0) / 5.0 - 1.0
            image = torch.as_tensor(dataset.condition_image(int(pair[0])).transpose(2, 0, 1)).unsqueeze(0).float()
            start = torch.tensor(gt_unit[0][None], dtype=torch.float32)
            goal = torch.tensor(gt_unit[-1][None], dtype=torch.float32)
            hits = []
            for draw in range(args.draws):
                out = sampler.sample(image=image, start=start, goal=goal,
                                     seed=pair_seed(mid, traj, draw), mode="baseline")
                pred = np.asarray(out["trajectory"][0], dtype=np.float64)
                if not np.all(np.isfinite(pred)):
                    hits.append(-1)
                    continue
                metres = to_metres(pred) - 5.0
                hits.append(int(wall_hits(blocked, metres)) + segment_hits(blocked, metres))
            collided = sum(1 for h in hits if h > 0)
            row = {"mid": mid, "traj": traj, "draws": args.draws,
                   "hits": hits, "collided_draws": collided,
                   "robust": bool(collided == args.draws), "marginal": bool(0 < collided < args.draws),
                   "clean": bool(collided == 0)}
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            if n % 25 == 0:
                print("%d/%d  %.2f s/pair" % (n, len(todo), (time.time() - started) / n), flush=True)

    rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print("checked %d pairs: robust %d, marginal %d, clean under all draws %d"
          % (len(rows), sum(1 for r in rows if r["robust"]),
             sum(1 for r in rows if r["marginal"]), sum(1 for r in rows if r["clean"])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
