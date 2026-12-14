"""Step-by-step visualisation of Gauge sampling on samples the branch never saw.

The pairing table only covers maps 200-249, so any other map id resolves to a
trajectory the side branch was never trained on. The convex regions are the ones
the sample itself carries (the GT-guided 160-region sequence `build_gauge_sample`
produces), which isolates what the trained branch does with a correct geometric
condition and keeps the guide trajectory out of the picture.

Every panel shows the map, a subset of the regions, the GT trajectory, the Gauge
prediction `x0_hat` at that timestep and, for reference, what the plain DiPPeR
loop (mode="baseline") predicts at the same timestep. A sample whose inverse Gauge
map fails is still plotted: the panels after the first failure are marked, and
the sampler itself reports that sample as invalid.

    & $py scripts\visualise_sampling.py --side-checkpoint outputs\gauge_train_full\gauge_side_branch.pt
    & $py scripts\visualise_sampling.py --maps 10,80,150,320 --traj 3 --device cuda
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

from safety_diffusion.data import MazeDataset
from safety_diffusion.data.gauge_dataset import build_gauge_sample
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule, gauge_values, phase_table
from safety_diffusion.gauge.mapping import MAX_AMPLIFICATION
from safety_diffusion.geometry import vertices_from_halfspaces
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import make_iris_adapter
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
RESOLUTION_M = 0.1
DEFAULT_TIMESTEPS = "99,90,89,80,60,40,20,0"


def to_metres(points_unit: np.ndarray) -> np.ndarray:
    return (np.asarray(points_unit, dtype=np.float64) + 1.0) * 5.0


def draw_regions(ax, A, bias, centre, mask, every: int = 6) -> int:
    from matplotlib.patches import Polygon as MplPolygon

    drawn = 0
    for i in range(0, A.shape[0], every):
        keep = np.asarray(mask[i], dtype=bool)
        if int(keep.sum()) < 3:
            continue
        try:
            verts = vertices_from_halfspaces(A[i][keep], bias[i][keep], centre[i])
        except Exception:
            continue
        ax.add_patch(MplPolygon(to_metres(verts), closed=True, facecolor="tab:green",
                                alpha=0.12, edgecolor="none"))
        drawn += 1
    return drawn


def step_metrics(x0_unit: np.ndarray, sample) -> dict:
    g = gauge_values(x0_unit, sample.centre, sample.A, sample.bias, sample.mask)
    metres = to_metres(x0_unit)
    gt = to_metres(sample.gt_trajectory)
    return {
        "inside_fraction": float((g < 1.0).mean()),
        "gauge_max": float(g.max()),
        "ade_m": float(np.linalg.norm(metres - gt, axis=1).mean()),
        "fde_m": float(np.linalg.norm(metres[-1] - gt[-1])),
        "wall_hits": int(wall_hits(sample.blocked, metres - 5.0)),
    }


def _base_ade(entry, sample) -> float:
    return float(np.linalg.norm(to_metres(entry["x0_hat"][0]) - to_metres(sample.gt_trajectory),
                                axis=1).mean())


def plot_sample(path: Path, sample, recorded, baseline, timesteps, first_failure_t) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_t = {int(entry["t"]): entry for entry in recorded}
    base_by_t = {int(entry["t"]): entry for entry in baseline}
    gt = to_metres(sample.gt_trajectory)
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 13.5))
    flat = axes.ravel()
    extent = [0, sample.blocked.shape[1] * RESOLUTION_M,
              0, sample.blocked.shape[0] * RESOLUTION_M]

    for ax, t in zip(flat[:len(timesteps)], timesteps):
        entry = by_t[int(t)]
        x0 = to_metres(entry["x0_hat"][0])
        stats = step_metrics(entry["x0_hat"][0], sample)
        ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent)
        draw_regions(ax, sample.A, sample.bias, sample.centre, sample.mask)
        ax.plot(gt[:, 0], gt[:, 1], "--", color="tab:blue", lw=1.3, label="GT")
        if int(t) in base_by_t:
            pts = to_metres(base_by_t[int(t)]["x0_hat"][0])
            ax.plot(pts[:, 0], pts[:, 1], "-", color="0.45", lw=1.0, alpha=0.9, label="baseline")
        ax.plot(x0[:, 0], x0[:, 1], "-", color="tab:red", lw=1.5, label="gauge")
        ax.plot(gt[0, 0], gt[0, 1], "o", color="tab:cyan", ms=5)
        ax.plot(gt[-1, 0], gt[-1, 1], "*", color="tab:purple", ms=10)
        lam = entry["lambda"]
        lam_text = "inf" if not np.isfinite(lam) else "%.2f" % lam
        broken = first_failure_t is not None and int(t) <= int(first_failure_t)
        ax.set_title("t=%d (n=%d) %s  lambda=%s  gate=%.2f%s\ninside %.0f%%  ADE %.2f m (baseline %.2f)  walls %d"
                     % (t, entry["n"], entry["stage"], lam_text, entry["gate"],
                        "  [after inverse failure]" if broken else "",
                        100.0 * stats["inside_fraction"], stats["ade_m"],
                        _base_ade(base_by_t[int(t)], sample) if int(t) in base_by_t else float("nan"),
                        stats["wall_hits"]), fontsize=9)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])

    ax = flat[len(timesteps)]
    ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent)
    draw_regions(ax, sample.A, sample.bias, sample.centre, sample.mask)
    colours = plt.cm.viridis(np.linspace(0.1, 0.9, len(timesteps)))
    for colour, t in zip(colours, timesteps):
        pts = to_metres(by_t[int(t)]["x0_hat"][0])
        ax.plot(pts[:, 0], pts[:, 1], "-", color=colour, lw=0.9, alpha=0.85, label="t=%d" % t)
    ax.plot(gt[:, 0], gt[:, 1], "--", color="tab:blue", lw=1.6, label="GT")
    ax.set_title("gauge predictions overlaid", fontsize=9)
    ax.legend(loc="lower right", fontsize=7)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    for ax in flat[len(timesteps) + 1:]:
        ax.axis("off")
    flat[0].legend(loc="upper right", fontsize=7)
    note = "no inverse failure" if first_failure_t is None else \
        "first inverse-map failure at t=%d; the sampler reports this sample as invalid" % first_failure_t
    fig.suptitle("maze_%d traj_%d  switch at t=%d, lambda=%.1f afterwards  (every 6th region drawn)\n%s"
                 % (sample.diagnostics["map_in_name"], sample.diagnostics["traj_index"],
                    phase_table()["switch_timestep"], phase_table()["constrained_lambda"],
                    note), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)

    final = recorded[-1]["x0_hat"][0]
    final_base = baseline[-1]["x0_hat"][0]
    return {
        "figure": str(path),
        "final": step_metrics(final, sample),
        "final_baseline": step_metrics(final_base, sample),
        "start_error_m": float(np.linalg.norm(to_metres(final)[0] - gt[0])),
        "goal_error_m": float(np.linalg.norm(to_metres(final)[-1] - gt[-1])),
        "min_margin": float(np.asarray(sample.gt_inside_margin).min()),
        "steps": [{"t": int(e["t"]), "stage": e["stage"],
                   "lambda": (None if not np.isfinite(e["lambda"]) else float(e["lambda"])),
                   "gate": float(e["gate"]),
                   "baseline_ade_m": _base_ade(base_by_t[int(e["t"])], sample),
                   **step_metrics(e["x0_hat"][0], sample)} for e in recorded],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--side-checkpoint", type=Path, required=True,
                        help="trained side branch (gauge_side_branch.pt)")
    parser.add_argument("--maps", type=str, default="10,80,150,320",
                        help="map ids outside 200-249 are unseen by the branch")
    parser.add_argument("--traj", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timesteps", type=str, default=DEFAULT_TIMESTEPS)
    parser.add_argument("--no-side", action="store_true",
                        help="ablation: keep the Gauge maps but never inject the polygon token")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "visualise_sampling")
    args = parser.parse_args()

    timesteps = [int(t) for t in args.timesteps.split(",") if t.strip()]
    dataset = MazeDataset()
    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device=args.device)
    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=args.device)
    policy.eval()
    policy.load_side_branch(args.side_checkpoint)
    # the side branch is built on the CPU; the training entry moves it the same way
    policy.to(args.device)
    print("loaded side branch %s" % args.side_checkpoint)

    sampler = GaugeSampler(policy,
                           alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark",
                           side_branch=not args.no_side)

    report = {"schedule": phase_table(), "device": args.device, "seed": args.seed,
              "timesteps": timesteps, "samples": [], "skipped": []}

    for mid in [int(m) for m in args.maps.split(",") if m.strip()]:
        try:
            sample = build_gauge_sample(mid, args.traj, dataset=dataset, adapter=adapter,
                                        device=args.device)
        except Exception as exc:
            report["skipped"].append({"mid": mid, "traj": args.traj,
                                      "reason": f"{type(exc).__name__}: {exc}"})
            print("maze_%d traj_%d skipped: %s: %s" % (mid, args.traj, type(exc).__name__, exc))
            continue
        if not sample.sample_valid:
            report["skipped"].append({"mid": mid, "traj": args.traj, "reason": "GT outside regions"})
            print("maze_%d traj_%d skipped: GT outside its regions" % (mid, args.traj))
            continue
        margin = float(np.asarray(sample.gt_inside_margin).min())
        if margin < 1.0 / MAX_AMPLIFICATION:
            report["skipped"].append({"mid": mid, "traj": args.traj,
                                      "reason": f"GT margin {margin:.3e} below 1/MAX_AMPLIFICATION"})
            print("maze_%d traj_%d skipped: margin %.3e too small" % (mid, args.traj, margin))
            continue

        sample.diagnostics["map_in_name"] = int(mid)
        sample.diagnostics["traj_index"] = int(args.traj)
        regions = (sample.A[None], sample.bias[None], sample.centre[None], sample.mask[None])
        image = torch.as_tensor(sample.occupancy).permute(2, 0, 1).unsqueeze(0)
        start = torch.tensor(sample.start[None], dtype=torch.float32)
        goal = torch.tensor(sample.goal[None], dtype=torch.float32)

        result = sampler.sample(image=image, start=start, goal=goal,
                                region_provider=lambda guide, dev: regions,
                                seed=args.seed, record_steps=True)
        base = sampler.sample(image=image, start=start, goal=goal, seed=args.seed,
                              mode="baseline", record_steps=True)
        first_failure_t = result["failures"][0]["t"] if result["failures"] else None

        entry = plot_sample(args.out / ("maze_%d_traj_%d.png" % (mid, args.traj)),
                            sample, result["trajectory_steps"], base["trajectory_steps"],
                            timesteps, first_failure_t)
        entry.update({"mid": int(mid), "traj": int(args.traj),
                      "map_used": int(sample.diagnostics["map_used"]),
                      "pairing_status": sample.diagnostics["pairing_status"],
                      "sampler_valid": bool(result["valid"][0]),
                      "inverse_failures": len(result["failures"]),
                      "first_failure_t": first_failure_t})
        report["samples"].append(entry)
        print("maze_%d traj_%d  valid=%s  failures=%d (first t=%s)  final inside %.0f%%  "
              "ADE %.3f m vs baseline %.3f m  walls %d"
              % (mid, args.traj, result["valid"][0], len(result["failures"]), first_failure_t,
                 100.0 * entry["final"]["inside_fraction"], entry["final"]["ade_m"],
                 entry["final_baseline"]["ade_m"], entry["final"]["wall_hits"]), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("wrote", args.out / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
