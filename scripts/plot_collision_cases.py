"""Draw a few pairs where the official model collides and the Gauge pipeline does not.

Each panel shows the blocked cells, the dataset trajectory (GT), the plain
DiPPeR prediction (red) and the constrained prediction (green) for one pair.
Both predictions use seed 0, exactly as in the audits.

    $env:PYTHONPATH="src"; & $py scripts\plot_collision_cases.py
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data.gauge_dataset import load_sample
from safety_diffusion.data.sample_cache import sample_path
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
SIDE = ROOT / "outputs/gauge_train_160c_s0p1/gauge_side_branch.pt"


def to_metres(points: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) + 1.0) * 5.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    parser.add_argument("--pairs", default="224:39,246:75,200:9,226:8")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/collision_audit/collision_cases.png")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    pairs = [tuple(int(v) for v in item.split(":")) for item in args.pairs.split(",") if item.strip()]
    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=args.device)
    policy.eval()
    policy.load_side_branch(SIDE)
    policy.to(args.device)
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark")

    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 4.9))
    for ax, (mid, k) in zip(np.atleast_1d(axes), pairs):
        sample = load_sample(sample_path(args.cache_dir, mid, k))
        ax.imshow(np.asarray(sample.blocked, dtype=float), origin="lower",
                  extent=[0, 10, 0, 10], cmap="gray_r", vmin=0.0, vmax=1.0)
        image = torch.as_tensor(np.asarray(sample.occupancy).transpose(2, 0, 1)).unsqueeze(0).float()
        start = torch.tensor(np.asarray(sample.start)[None], dtype=torch.float32)
        goal = torch.tensor(np.asarray(sample.goal)[None], dtype=torch.float32)
        regions = (sample.A[None], sample.bias[None], sample.centre[None], sample.mask[None])
        plain = sampler.sample(image=image, start=start, goal=goal, seed=args.seed, mode="baseline")
        constrained = sampler.sample(image=image, start=start, goal=goal,
                                     region_provider=lambda g, dev: regions,
                                     seed=args.seed, mode="gauge")
        gt = to_metres(sample.gt_trajectory)
        base = to_metres(np.asarray(plain["trajectory"][0]))
        gauge = to_metres(np.asarray(constrained["trajectory"][0]))
        ax.plot(gt[:, 0], gt[:, 1], color="tab:blue", lw=2.2, label="dataset trajectory")
        ax.plot(base[:, 0], base[:, 1], color="tab:red", lw=1.1, alpha=0.9, label="official model")
        ax.plot(gauge[:, 0], gauge[:, 1], color="tab:green", lw=1.6, label="constrained")
        ax.scatter(gt[0, 0], gt[0, 1], marker="o", s=40, color="tab:blue", zorder=5)
        ax.scatter(gt[-1, 0], gt[-1, 1], marker="*", s=90, color="tab:blue", zorder=5)
        ax.set_title("maze_%d traj_%d" % (mid, k), fontsize=11)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
    axes_flat = np.atleast_1d(axes)
    axes_flat[0].set_ylabel("y (m)")
    for ax in axes_flat:
        ax.set_xlabel("x (m)")
    axes_flat[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("pairs where the official model crosses a wall, seed %d" % args.seed, fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_name(args.out.name + ".tmp.png")
    fig.savefig(staging, dpi=150)
    staging.replace(args.out)
    print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
