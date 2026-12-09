"""Visualize clean x0_hat trajectory predictions across every DDPM denoising step."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dipper import (  # noqa: E402
    DDPMSchedule,
    MapSpec,
    evaluate_path,
    load_cost_map,
    load_map,
    load_policy,
    plan,
)
from dipper.viz import _decorate, _to_pixels  # noqa: E402


def _mean_dist_to_ref(path: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(path[:, None, :] - ref[None, :, :], axis=2).min(axis=1).mean())


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Visualize clean x0_hat trajectory at every denoising step.")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "model_logg_epoch_5_batch_71999.pth")
    parser.add_argument("--out-dir", type=Path, default=root / "demo")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--device", default=default_device)
    args = parser.parse_args(argv)

    spec = MapSpec()
    policy = load_policy(args.checkpoint, device=args.device)
    timesteps = DDPMSchedule.squaredcos_cap_v2().timesteps(100).tolist()  # 99..0

    cases = [
        ("maze_3603_traj_25", root / "assets" / "samples" / "maze_occu_3603.png",
         root / "assets" / "samples" / "maze_3603_traj_25.npy", None, 160),
        ("maze_1831_traj_11[0:160]", root / "assets" / "samples" / "maze_occu_1831.png",
         root / "assets" / "samples" / "maze_1831_traj_11.npy", 160, 160),
        ("maze_2540_traj_26[0:160]", root / "assets" / "samples" / "maze_occu_2540.png",
         root / "assets" / "samples" / "maze_2540_traj_26.npy", 160, 160),
        ("maze_6763_traj_51", root / "assets" / "samples" / "maze_occu_6763.png",
         root / "assets" / "samples" / "maze_6763_traj_51.npy", None, 52),
    ]

    results = []
    for name, map_path, traj_path, slice_end, ps in cases:
        cost = load_cost_map(map_path, spec=spec)
        img = load_map(map_path, spec=spec)
        ref = np.load(traj_path).astype(np.float64).T
        if slice_end is not None:
            ref = ref[:slice_end]
        out = plan(
            policy, img, ref[0], ref[-1], spec=spec,
            path_steps=ps, diffusion_steps=100, seed=args.seed,
            device=args.device, keep_clean_frames=True,
            num_samples=args.num_samples, cost_map=cost,
        )
        assert out.clean_frames is not None and len(out.clean_frames) == 100
        colls, dists, lens = [], [], []
        for x0 in out.clean_frames:
            m = evaluate_path(x0, cost, spec=spec)
            colls.append(m.collision_fraction)
            dists.append(_mean_dist_to_ref(x0, ref))
            lens.append(m.path_length_m)
        results.append({
            "name": name, "cost": cost, "ref": ref, "out": out,
            "colls": colls, "dists": dists, "lens": lens,
        })
        print(
            f"{name:26s}: t=99 coll={colls[0]:.3f} dist={dists[0]:.2f}m | "
            f"t=50 coll={colls[49]:.3f} dist={dists[49]:.2f}m | "
            f"t=0 coll={colls[-1]:.4f} dist={dists[-1]:.3f}m L={lens[-1]:.2f}m"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Key-step grid for the first case (maze_3603_traj_25)
    c0 = results[0]
    pick_t = [99, 95, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0]
    fig, axes = plt.subplots(3, 4, figsize=(11.5, 8.8))
    for ax, t_val in zip(axes.ravel(), pick_t):
        step_idx = 99 - t_val
        x0 = c0["out"].clean_frames[step_idx]
        _decorate(ax, c0["cost"], spec, f"t={t_val:2d}  coll={c0['colls'][step_idx]:.3f}  err={c0['dists'][step_idx]:.2f}m")
        pg = _to_pixels(c0["ref"], spec)
        pp = _to_pixels(x0, spec)
        ax.plot(pg[:, 0], pg[:, 1], color="tab:blue", lw=1.1, alpha=0.55, label="GT")
        ax.plot(pp[:, 0], pp[:, 1], color="tab:red", lw=1.5, label="clean x0_hat")
        ax.scatter([pp[0, 0]], [pp[0, 1]], c="lime", edgecolors="black", lw=0.4, s=12, zorder=5)
        ax.scatter([pp[-1, 0]], [pp[-1, 1]], c="gold", edgecolors="black", lw=0.4, s=12, zorder=5)
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=True)
    fig.suptitle(f"DiPPeR clean x0_hat evolution ({c0['name']}, seed={args.seed})", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out_dir / "denoising_steps_grid.png", dpi=140)
    plt.close(fig)

    # 2. All-100-steps overlay + per-step metrics across all 4 official cases
    cmap = plt.get_cmap("viridis")
    colors = [cmap(i / 99.0) for i in range(100)]
    fig = plt.figure(figsize=(14.5, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.0])

    for col, res in enumerate(results):
        ax = fig.add_subplot(gs[0, col])
        _decorate(ax, res["cost"], spec, f"{res['name']}\n(final coll={res['colls'][-1]:.4f})")
        pg = _to_pixels(res["ref"], spec)
        ax.plot(pg[:, 0], pg[:, 1], color="tab:blue", lw=2.0, alpha=0.65, label="GT")
        for i, x0 in enumerate(res["out"].clean_frames):
            pp = _to_pixels(x0, spec)
            ax.plot(pp[:, 0], pp[:, 1], color=colors[i], lw=0.75, alpha=0.7)
        pf = _to_pixels(res["out"].clean_frames[-1], spec)
        ax.plot(pf[:, 0], pf[:, 1], color="tab:red", lw=1.6, label="t=0")
        ax.scatter([pf[0, 0]], [pf[0, 1]], c="lime", edgecolors="black", lw=0.4, s=12, zorder=6)
        ax.scatter([pf[-1, 0]], [pf[-1, 1]], c="gold", edgecolors="black", lw=0.4, s=12, zorder=6)
        if col == 0:
            ax.legend(fontsize=7, loc="upper right", frameon=True)

    sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 99))
    sm.set_array([])
    fig.subplots_adjust(left=0.05, right=0.91, top=0.95, bottom=0.08, hspace=0.25, wspace=0.20)
    cbar_ax = fig.add_axes([0.925, 0.54, 0.015, 0.39])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("denoising iteration (0: t=99 -> 99: t=0)", fontsize=8)

    xs = np.arange(100)
    ax_c = fig.add_subplot(gs[1, 0:2])
    ax_d = fig.add_subplot(gs[1, 2:4])
    for res in results:
        ax_c.plot(xs, res["colls"], lw=1.4, label=res["name"])
        ax_d.plot(xs, res["dists"], lw=1.4, label=res["name"])
    ax_c.set_title("Clean x0_hat collision fraction vs denoising step", fontsize=9)
    ax_c.set_xlabel("denoising iteration (0=t99, 99=t0)", fontsize=8)
    ax_c.set_ylabel("collision fraction", fontsize=8)
    ax_c.grid(alpha=0.3)
    ax_c.legend(fontsize=7)

    ax_d.set_title("Clean x0_hat mean distance to GT (m) vs denoising step", fontsize=9)
    ax_d.set_xlabel("denoising iteration (0=t99, 99=t0)", fontsize=8)
    ax_d.set_ylabel("distance to GT (m)", fontsize=8)
    ax_d.grid(alpha=0.3)
    ax_d.legend(fontsize=7)

    fig.savefig(args.out_dir / "denoising_all_steps_overlay.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out_dir / 'denoising_steps_grid.png'} and {args.out_dir / 'denoising_all_steps_overlay.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
