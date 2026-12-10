"""Step-by-step view of the constrained phase without injected noise.

Runs the Gauge sampler twice from the same seed, once with the production
`CONSTRAINED_NOISE_SCALE = 0` (posterior mean only) and once with the old
`1.0` (noise on every step), records the decoded `x0_hat` at each constrained
step and draws a montage plus an ADE / crease curve. The regions come from the
sample's own GT-guided sequence, so the geometry is correct and only the
sampler behaviour differs.

    & $py scripts\visualise_constrained_steps.py --pairs "233:14,200:3" --every 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from safety_diffusion.data.gauge_dataset import load_sample
from safety_diffusion.data.sample_cache import sample_path
from safety_diffusion.gauge import diffusion_schedule
from safety_diffusion.gauge.schedule import GUIDANCE_STEPS, NUM_TIMESTEPS
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISAdapter
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box
from safety_diffusion.sampling.safe_guide import search_safe_path, simplify_path, smooth_path
from safety_diffusion.training import GaugeSampler

import visualise_sampling as vs

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
RESOLUTION_M = 0.1


def crease_m(points_unit: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(points_unit, n=2, axis=0), axis=1).mean() * 5.0)


def sample_regions(sample):
    def provider(guide_unit, device_name):
        return (sample.A[None], sample.bias[None], sample.centre[None], sample.mask[None])
    return provider


def search_regions(sample, adapter, trace):
    """Regions from the safe-guide search, exactly as scripts/demo_safe_guide_pipeline.py builds them."""
    blocked = np.asarray(sample.blocked)

    def provider(guide_unit, device_name):
        guide = np.asarray(guide_unit[0], dtype=np.float64)
        path_m, info = search_safe_path(blocked, guide, inflation_cells=3)
        smoothed = simplify_path(smooth_path(path_m, iterations=3), tolerance_m=0.05)
        seq, stations_m = regions_from_guide(smoothed - 5.0, blocked, adapter, stations=80,
                                             on_invalid="copy_previous")
        A, bias, centre, mask = regions_to_unit_box(seq)
        trace.update({"guide": guide, "path_m": path_m,
                      "guide_walls": int(wall_hits(blocked, vs.to_metres(guide) - 5.0)),
                      "searched_length_m": float(info.get("searched_length_m", float("nan")))})
        return A[None], bias[None], centre[None], mask[None]

    return provider


def run(policy, sample, noise_scale: float, seed: int, provider=None, trace=None) -> list:
    image = torch.as_tensor(np.asarray(sample.occupancy).transpose(2, 0, 1)).unsqueeze(0).float()
    start = torch.tensor(np.asarray(sample.start)[None], dtype=torch.float32)
    goal = torch.tensor(np.asarray(sample.goal)[None], dtype=torch.float32)
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device="cuda", on_inverse_failure="mark",
                           constrained_noise_scale=noise_scale)
    result = sampler.sample(image=image, start=start, goal=goal,
                            region_provider=provider or sample_regions(sample), seed=seed,
                            record_steps=True)
    rows = []
    for entry in result["trajectory_steps"]:
        if entry["stage"] != "gauge":
            continue
        x0 = np.asarray(entry["x0_hat"][0], dtype=np.float64)
        stats = vs.step_metrics(x0, sample)
        rows.append({"t": int(entry["t"]), "x0": x0, "ade": stats["ade_m"],
                     "walls": stats["wall_hits"], "inside": stats["inside_fraction"],
                     "crease": crease_m(x0)})
    rows.sort(key=lambda r: -r["t"])
    return rows


def draw_montage(path: Path, sample, rows, stride: int, noise_scale: float, seed: int,
                 guide=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start = int(rows[0]["t"])
    picked = [r for r in rows if (start - int(r["t"])) % stride == 0]
    if rows[-1] not in picked:
        picked.append(rows[-1])
    cols = 4
    nrows = int(np.ceil(len(picked) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(3.6 * cols, 3.4 * nrows + 0.8))
    flat = np.atleast_1d(axes).ravel()
    gt = vs.to_metres(sample.gt_trajectory)
    extent = [0, sample.blocked.shape[1] * RESOLUTION_M, 0, sample.blocked.shape[0] * RESOLUTION_M]
    for ax, row in zip(flat, picked):
        pts = vs.to_metres(row["x0"])
        ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent)
        vs.draw_regions(ax, sample.A, sample.bias, sample.centre, sample.mask, every=8)
        if guide is not None:
            gpts = vs.to_metres(guide)
            ax.plot(gpts[:, 0], gpts[:, 1], "--", color="tab:orange", lw=0.9, alpha=0.8)
        ax.plot(gt[:, 0], gt[:, 1], "--", color="tab:blue", lw=1.1)
        ax.plot(pts[:, 0], pts[:, 1], "-", color="tab:red", lw=1.4)
        ax.plot(gt[0, 0], gt[0, 1], "o", color="tab:cyan", ms=4)
        ax.plot(gt[-1, 0], gt[-1, 1], "*", color="tab:purple", ms=8)
        ax.set_title("t=%d  ADE %.3f m  crease %.4f m\ninside %.0f%%  walls %d"
                     % (row["t"], row["ade"], row["crease"], 100.0 * row["inside"], row["walls"]),
                     fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in flat[len(picked):]:
        ax.axis("off")
    fig.suptitle("constrained phase, noise scale %g (seed %d): decoded $\\hat{x}_0$ every %d steps"
                 % (noise_scale, seed, stride), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    staging = path.with_name(path.name + ".tmp.png")
    fig.savefig(staging, dpi=130)
    staging.replace(path)
    plt.close(fig)


def draw_curves(path: Path, quiet, noisy, seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = [r["t"] for r in quiet]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for ax, key, label in ((axes[0], "ade", "ADE (m)"), (axes[1], "crease", "mean second difference (m)")):
        ax.plot(ts, [r[key] for r in quiet], "-o", ms=3, color="tab:green", label="noise scale 0")
        ax.plot([r["t"] for r in noisy], [r[key] for r in noisy], "-s", ms=3, color="tab:orange",
                label="noise scale 1.0")
        ax.set_xlabel("diffusion timestep t (decreasing)")
        ax.set_ylabel(label)
        ax.invert_xaxis()
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("constrained phase from the same seed %d: noise on vs off" % seed, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path.with_name(path.name + ".tmp.png"), dpi=140)
    (path.with_name(path.name + ".tmp.png")).replace(path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", default="233:14")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    parser.add_argument("--side-checkpoint", type=Path,
                        default=ROOT / "outputs/gauge_train_200maps/gauge_side_branch.pt")
    parser.add_argument("--guide", choices=("gt", "search"), default="gt",
                        help="gt: the sample's own GT-guided regions; search: run the safe-guide search first")
    parser.add_argument("--every", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/constrained_steps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device="cuda")
    policy.eval()
    policy.load_side_branch(args.side_checkpoint)
    policy.to("cuda")

    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu") if args.guide == "search" else None
    summary = []
    for piece in args.pairs.split(","):
        mid, traj = (int(v) for v in piece.strip().split(":"))
        sample = load_sample(sample_path(args.cache_dir, mid, traj))
        trace: dict = {}
        provider = search_regions(sample, adapter, trace) if args.guide == "search" else None
        quiet = run(policy, sample, 0.0, args.seed, provider, trace)
        noisy = run(policy, sample, 1.0, args.seed, provider, trace)
        stem = "constrained_%s_maze_%d_traj_%d" % (args.guide, mid, traj)
        draw_montage(args.out / (stem + "_steps.png"), sample, quiet, max(int(args.every), 1), 0.0, args.seed,
                     guide=trace.get("guide"))
        draw_curves(args.out / (stem + "_curves.png"), quiet, noisy, args.seed)
        final = quiet[-1]
        row = {"map": mid, "traj": traj, "steps": len(quiet),
               "final_ade_m": round(final["ade"], 4), "final_crease_m": round(final["crease"], 4),
               "final_inside": final["inside"], "final_walls": final["walls"],
               "noisy_final_ade_m": round(noisy[-1]["ade"], 4),
               "noisy_final_crease_m": round(noisy[-1]["crease"], 4),
               "max_crease_quiet": round(max(r["crease"] for r in quiet), 4),
               "max_crease_noisy": round(max(r["crease"] for r in noisy), 4),
               "guide_ade_m": round(float(np.linalg.norm(
                   vs.to_metres(trace["guide"]) - vs.to_metres(sample.gt_trajectory), axis=1).mean()), 4)
               if "guide" in trace else None,
               "guide_wall_hits": trace.get("guide_walls"),
               "searched_length_m": trace.get("searched_length_m")}
        summary.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
