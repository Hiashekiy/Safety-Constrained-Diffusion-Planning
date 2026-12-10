"""Why the sampled Gauge trajectory creases: a three-panel diagnosis.

    & $py scripts/diagnose_gauge_snr.py --map 150 --traj 3 --out outputs/diagnose

Panel (a): the network input x_t = F_{P,1}(z_t) at t = 60, with the latent drawn
from the training distribution z_t = sqrt(alpha) z_0 + sqrt(1-alpha) eps and
eps ~ N(0, I); the forward map collapses it onto the region centres.
Panel (b): how much of the trajectory survives the map, against the timestep.
Panel (c): the trajectory the sampler actually returned, decoded from its final
latent with the same per-region map.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.data.gauge_dataset import build_gauge_sample
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.gauge.mapping import forward_map, gauge_values, inverse_map
from safety_diffusion.sampling import NeuralIRISAdapter

RESOLUTION_M = 0.1


def to_metres(points):
    return (np.asarray(points, dtype=np.float64) + 1.0) * 5.0


def curvature(points):
    return np.linalg.norm(np.diff(points, n=2, axis=0), axis=-1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=int, default=150)
    parser.add_argument("--traj", type=int, default=3)
    parser.add_argument("--final", type=Path, default=ROOT / "outputs/_scratch/zz_final.npy",
                        help="final trajectory in metres, saved by the sampler probe")
    parser.add_argument("--t", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/diagnose")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dataset = MazeDataset()
    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")
    sample = build_gauge_sample(args.map, args.traj, dataset=dataset, adapter=adapter, device="cpu")
    A, bias, centre, mask = sample.A, sample.bias, sample.centre, sample.mask
    alphas = diffusion_schedule()["alphas_cumprod"]
    z0, _ = inverse_map(sample.gt_trajectory, centre, A, bias, 1.0, mask, strict=False)
    rng = np.random.default_rng(args.seed)

    def at(t):
        alpha = float(alphas[t])
        z = np.sqrt(alpha) * z0 + np.sqrt(1.0 - alpha) * rng.standard_normal(z0.shape)
        return forward_map(z, centre, A, bias, 1.0, mask), z, gauge_values(z, centre, A, bias, mask)

    x_t, z_t, g_t = at(args.t)
    ts = np.arange(args.t + 1)
    rows = [at(int(t)) for t in ts]
    outside = np.array([(g > 1.0).mean() for _, _, g in rows])
    survive = np.array([np.linalg.norm(x - centre, axis=1).sum() /
                        np.linalg.norm(z - centre, axis=1).sum() for x, z, _ in rows])

    gt = to_metres(sample.gt_trajectory)
    final = np.load(args.final)
    extent = [0, sample.blocked.shape[1] * RESOLUTION_M, 0, sample.blocked.shape[0] * RESOLUTION_M]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6))

    ax = axes[0]
    ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent)
    ax.plot(gt[:, 0], gt[:, 1], "-", color="tab:blue", lw=1.6, label="GT trajectory")
    xt = to_metres(x_t)
    ax.plot(xt[:, 0], xt[:, 1], "-", color="tab:red", lw=1.0, alpha=0.9,
            label="network input $x_t = F(z_t)$")
    ax.plot(*to_metres(centre).T, ".", color="tab:green", ms=2.5, alpha=0.6,
            label="region centres $c_i$")
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
    ax.set_title("(a) at t=%d the input is noise around the centres:\n%.0f%% of latent points sit outside their "
                 "region ($g>1$), window $\\approx$2 m" % (args.t, 100.0 * (g_t > 1.0).mean()), fontsize=10)
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    ax.plot(ts, 100.0 * outside, "-o", ms=3, color="tab:purple", label="noise puts the point outside its region ($g>1$)")
    ax.set_xlabel("diffusion timestep t (higher = noisier)"); ax.set_ylabel("percent of the 160 points")
    ax.set_ylim(0, 105); ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(ts, survive, "-s", ms=3, color="tab:orange", label="signal surviving the map")
    ax2.set_ylabel("$\\|x_t-c\\| / \\|z_t-c\\|$")
    ax2.set_ylim(0, 1.0)
    handles = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    ax.legend(handles, [h.get_label() for h in handles], loc="center right", fontsize=8)
    ax.set_title("(b) latent noise is ~8x the region half-width, so the map\nkeeps only %.0f%% of the displacement at mid-t"
                 % (100.0 * survive[args.t]), fontsize=10)

    ax = axes[2]
    ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent)
    ax.plot(gt[:, 0], gt[:, 1], "-", color="tab:blue", lw=1.4, label="GT")
    ax.plot(final[:, 0], final[:, 1], "-", color="tab:red", lw=1.2, label="sampled (decoded)")
    ax.set_xlim(final[:, 0].min() - 1, final[:, 0].max() + 1)
    ax.set_ylim(final[:, 1].min() - 1, final[:, 1].max() + 1)
    ax.set_title("(c) decoded sample: mean second difference %.2f m (GT %.3f m)"
                 % (curvature(final).mean(), curvature(gt).mean()), fontsize=10)
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("maze_%d traj_%d  why the Gauge trajectory creases: the latent noise dwarfs the region"
                 % (args.map, args.traj), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / ("gauge_latent_cause_maze_%d_traj_%d.png" % (args.map, args.traj))
    staging = path.with_name(path.name + ".tmp.png")
    fig.savefig(staging, dpi=140)
    staging.replace(path)
    plt.close(fig)

    print("wrote %s" % path)
    print("t=%d: outside %.0f%%, signal %.3f" % (args.t, 100 * outside[args.t], survive[args.t]))
    print("final curvature mean %.3f m max %.3f m; GT mean %.3f m"
          % (curvature(final).mean(), curvature(final).max(), curvature(gt).mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
