"""Visualise the trained side branch on a handful of cached samples.

Each panel draws the map, the 160 regions of the sample (faint), the dataset
trajectory (blue), the official model (red) and the constrained model (green),
and annotates both predictions with ADE, wall hits and the in-region fraction.
Pairs are read from the sample cache, so the regions come from the same build
the trainings used.

    $env:PYTHONPATH="src"; & $py scripts\visualise_trained_model.py
    $env:PYTHONPATH="src"; & $py scripts\visualise_trained_model.py --pairs "224:39,200:3" --seed 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Polygon as MplPolygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data.gauge_dataset import load_sample
from safety_diffusion.data.sample_cache import sample_path
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule, gauge_values
from safety_diffusion.geometry.halfspaces import vertices_from_halfspaces
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
SIDE = ROOT / "outputs/gauge_train_160c_s0p1/gauge_side_branch.pt"
DEFAULT_PAIRS = "224:39,246:75,200:9,200:3,225:1,150:3"


def to_metres(points: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) + 1.0) * 5.0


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


def describe(traj_unit: np.ndarray, sample) -> tuple[float, int, int, float]:
    metres = to_metres(traj_unit) - 5.0
    ade = float(np.linalg.norm(to_metres(traj_unit) - to_metres(sample.gt_trajectory), axis=1).mean())
    points = int(wall_hits(sample.blocked, metres))
    segments = segment_hits(sample.blocked, metres)
    g = gauge_values(traj_unit, sample.centre, sample.A, sample.bias, sample.mask)
    inside = float((g < 1.0).mean())
    return ade, points, segments, inside


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default=DEFAULT_PAIRS)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    parser.add_argument("--side-checkpoint", type=Path, default=SIDE)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/trained_model_cases")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paired-seeds", action="store_true",
                        help="derive the seed from (map, traj, draw) so the noise does not depend on batching")
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--every", type=int, default=8, help="draw every Nth region")
    args = parser.parse_args()

    pairs = [tuple(int(v) for v in item.split(":")) for item in args.pairs.split(",") if item.strip()]
    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=args.device)
    policy.eval()
    policy.load_side_branch(args.side_checkpoint)
    policy.to(args.device)
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark")

    columns = 3
    rows = int(np.ceil(len(pairs) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 5.0 * rows), squeeze=False)
    report = []
    for idx, (mid, k) in enumerate(pairs):
        ax = axes[idx // columns][idx % columns]
        sample = load_sample(sample_path(args.cache_dir, mid, k))
        ax.imshow(np.asarray(sample.blocked, dtype=float), origin="lower",
                  extent=[0, 10, 0, 10], cmap="gray_r", vmin=0.0, vmax=1.0)
        for i in range(0, sample.A.shape[0], max(int(args.every), 1)):
            try:
                poly = vertices_from_halfspaces(sample.A[i][None], sample.bias[i][None], sample.centre[i][None])
            except Exception:
                continue
            xy = to_metres(poly[0])
            ax.add_patch(MplPolygon(xy, closed=True, facecolor="tab:green", alpha=0.10,
                                    edgecolor="tab:green", linewidth=0.4))
        image = torch.as_tensor(np.asarray(sample.occupancy).transpose(2, 0, 1)).unsqueeze(0).float()
        start = torch.tensor(np.asarray(sample.start)[None], dtype=torch.float32)
        goal = torch.tensor(np.asarray(sample.goal)[None], dtype=torch.float32)
        regions = (sample.A[None], sample.bias[None], sample.centre[None], sample.mask[None])
        seed = pair_seed(mid, k, args.draw) if args.paired_seeds else args.seed
        plain = sampler.sample(image=image, start=start, goal=goal, seed=seed, mode="baseline")
        constrained = sampler.sample(image=image, start=start, goal=goal,
                                     region_provider=lambda g, dev: regions,
                                     seed=seed, mode="gauge")
        base = np.asarray(plain["trajectory"][0], dtype=np.float64)
        gauge = np.asarray(constrained["trajectory"][0], dtype=np.float64)
        gt = to_metres(sample.gt_trajectory)
        base_m = to_metres(base)
        gauge_m = to_metres(gauge)
        ax.plot(gt[:, 0], gt[:, 1], color="tab:blue", lw=2.0, label="dataset trajectory")
        ax.plot(base_m[:, 0], base_m[:, 1], color="tab:red", lw=1.0, alpha=0.9, label="official model")
        ax.plot(gauge_m[:, 0], gauge_m[:, 1], color="tab:green", lw=1.7, label="trained Gauge model")
        ax.scatter(gt[0, 0], gt[0, 1], marker="o", s=34, color="tab:blue", zorder=6)
        ax.scatter(gt[-1, 0], gt[-1, 1], marker="*", s=80, color="tab:blue", zorder=6)
        base_stats = describe(base, sample)
        gauge_stats = describe(gauge, sample)
        report.append({"mid": mid, "traj": k, "seed": seed,
                       "official": {"ade_m": base_stats[0], "wall_hits_points": base_stats[1],
                                    "wall_hits_segments": base_stats[2]},
                       "gauge": {"ade_m": gauge_stats[0], "wall_hits_points": gauge_stats[1],
                                 "wall_hits_segments": gauge_stats[2], "inside_fraction": gauge_stats[3]}})
        ax.set_title("maze_%d traj_%d\nofficial: ADE %.2f m, walls %d\ngauge: ADE %.2f m, walls %d, inside %.0f%%"
                     % (mid, k, base_stats[0], base_stats[2], gauge_stats[0], gauge_stats[2],
                        100.0 * gauge_stats[3]), fontsize=9)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    for idx in range(len(pairs), rows * columns):
        axes[idx // columns][idx % columns].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("trained side branch (%s), %s"
                 % (args.side_checkpoint.name,
                    "pair-specific seeds, draw %d" % args.draw if args.paired_seeds else "seed %d" % args.seed),
                 fontsize=12)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.90, bottom=0.075, wspace=0.18, hspace=0.32)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = "draw%d" % args.draw if args.paired_seeds else "seed%d" % args.seed
    path = args.out / ("trained_model_cases_%s.png" % tag)
    staging = path.with_name(path.name + ".tmp.png")
    fig.savefig(staging, dpi=150)
    staging.replace(path)
    import json
    (args.out / ("trained_model_cases_%s.json" % tag)).write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", path, flush=True)
    for row in report:
        print("maze_%d traj_%d  official ADE %.3f walls %d | gauge ADE %.3f walls %d inside %.3f"
              % (row["mid"], row["traj"], row["official"]["ade_m"], row["official"]["wall_hits_segments"],
                 row["gauge"]["ade_m"], row["gauge"]["wall_hits_segments"], row["gauge"]["inside_fraction"]),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
