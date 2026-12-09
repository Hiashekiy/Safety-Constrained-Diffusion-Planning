"""End-to-end demo: guide trajectory -> 180 regions -> Gauge sampling.

Runs the base DiPPeR network for the guidance phase, builds Neural-IRIS regions
from the resulting guide trajectory, then continues the reverse process in Gauge
coordinates. No training is involved.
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
from safety_diffusion.gauge import calibrate_lambda_max, diffusion_schedule, gauge_values
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import NeuralIRISAdapter
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISError
from safety_diffusion.geometry.regions import RegionValidityError
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
RESOLUTION_M = 0.1


def evaluate(trajectory: np.ndarray, guide, regions, blocked: np.ndarray,
             start_unit: np.ndarray, goal_unit: np.ndarray) -> dict:
    """Gauge margins, wall contacts and endpoint error of a sampled trajectory."""
    A, bias, centre, mask = regions
    g = gauge_values(trajectory, centre, A, bias, mask)
    world = (trajectory[0] + 1.0) * 5.0
    cols = np.floor(world[:, 0] / RESOLUTION_M).astype(int)
    rows = np.floor(world[:, 1] / RESOLUTION_M).astype(int)
    inside = (cols >= 0) & (cols < blocked.shape[1]) & (rows >= 0) & (rows < blocked.shape[0])
    walls = np.zeros(len(world), dtype=bool)
    walls[inside] = blocked[rows[inside], cols[inside]] > 0
    out = {
        "gauge_min": float(g.min()), "gauge_median": float(np.median(g)),
        "gauge_max": float(g.max()), "inside_fraction": float((g < 1.0).mean()),
        "wall_hits": int(walls.sum()),
        "start_error": float(np.linalg.norm(world[0] - (start_unit + 1.0) * 5.0)),
        "goal_error": float(np.linalg.norm(world[-1] - (goal_unit + 1.0) * 5.0)),
        "guide_wall_hits": 0,
        "path_length": float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum()),
    }
    if guide is not None:
        guide_world = (guide[0] + 1.0) * 5.0
        cols_g = np.floor(guide_world[:, 0] / RESOLUTION_M).astype(int)
        rows_g = np.floor(guide_world[:, 1] / RESOLUTION_M).astype(int)
        ok = ((cols_g >= 0) & (cols_g < blocked.shape[1]) & (rows_g >= 0)
              & (rows_g < blocked.shape[0]))
        hits = np.zeros(len(guide_world), dtype=bool)
        hits[ok] = blocked[rows_g[ok], cols_g[ok]] > 0
        metrics_guide = int(hits.sum())
    else:
        metrics_guide = 0
    out["guide_wall_hits"] = metrics_guide
    return out


def plot(path: Path, blocked: np.ndarray, trajectory: np.ndarray, guide, regions,
         metrics: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(blocked, origin="lower", cmap="gray_r",
              extent=[0, blocked.shape[1] * RESOLUTION_M, 0, blocked.shape[0] * RESOLUTION_M])
    A, bias, centre, mask = regions
    from safety_diffusion.geometry import vertices_from_halfspaces
    drawn, seen = 0, set()
    for i in range(A.shape[1]):
        keep = np.asarray(mask[0, i], dtype=bool)
        if not keep.any():
            continue
        edges = A[0, i][keep]
        offsets = bias[0, i][keep]
        key = (np.round(edges, 4).tobytes(), np.round(offsets, 4).tobytes())
        if key in seen:
            continue
        seen.add(key)
        try:
            verts = vertices_from_halfspaces(edges, offsets, np.asarray(centre[0, i], dtype=np.float64))
        except Exception:
            continue
        drawn += 1
        verts = (verts + 1.0) * 5.0
        ax.add_patch(MplPolygon(verts, closed=True, facecolor="tab:green", alpha=0.16,
                                edgecolor="none"))
    print("regions drawn: %d of %d (unique %d)" % (drawn, A.shape[1], len(seen)))
    final_world = (trajectory + 1.0) * 5.0
    if guide is not None:
        guide_world = (guide + 1.0) * 5.0
        ax.plot(guide_world[:, 0], guide_world[:, 1], "--", color="tab:orange", lw=1.2,
                label="guide t=90")
    ax.plot(final_world[:, 0], final_world[:, 1], "-", color="tab:red", lw=1.6, label="final")
    ax.plot(final_world[0, 0], final_world[0, 1], "o", color="tab:blue", ms=6)
    ax.plot(final_world[-1, 0], final_world[-1, 1], "*", color="tab:purple", ms=9)
    ax.set_title("gauge sampling: inside %.0f%%, wall hits %d, g max %.2f" %
                 (100.0 * metrics["inside_fraction"], metrics["wall_hits"], metrics["gauge_max"]))
    ax.set_xlim(0, blocked.shape[1] * RESOLUTION_M)
    ax.set_ylim(0, blocked.shape[0] * RESOLUTION_M)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", type=int, default=0)
    parser.add_argument("--traj", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stations", type=int, default=90)
    parser.add_argument("--lambda-scale", type=float, default=1.0,
                        help="multiply the calibrated lambda_max (diagnostic)") 
    parser.add_argument("--side-checkpoint", type=Path, default=None,
                        help="trained Gauge side branch (gauge_side_branch.pt); its lambda_max is reused")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "gauge_demo")
    args = parser.parse_args()

    device = "cpu"
    dataset = MazeDataset()
    blocked, traj_m, pair = dataset.sample(args.map, args.traj)
    print(f"sample maze_{args.map} traj_{args.traj} -> map {pair[0]} ({pair[3]})")

    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device=device)
    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=device)
    policy.eval()
    trained_lambda = None
    if args.side_checkpoint is not None:
        trained_lambda = policy.load_side_branch(args.side_checkpoint)
        print("loaded side branch %s (lambda_max %s)" % (args.side_checkpoint, trained_lambda))

    # calibrate lambda_max on the GT regions of this sample
    seq_gt, _ = regions_from_guide(traj_m, blocked, adapter, stations=args.stations)
    A_gt, bias_gt, centre_gt, mask_gt = regions_to_unit_box(seq_gt)
    gt_unit = (np.asarray(traj_m) + 5.0) / 5.0 - 1.0
    from safety_diffusion.sampling import fixed_count_stations
    gt_resampled = fixed_count_stations(gt_unit, 180)
    g_gt = gauge_values(gt_resampled, centre_gt, A_gt, bias_gt, mask_gt)
    lambda_max = calibrate_lambda_max(g_gt) * args.lambda_scale
    print("lambda_max %.3f, gt gauge max %.4f" % (lambda_max, float(g_gt.max())))
    if trained_lambda is not None:
        # Inference has to use the lambda_max the branch was trained with.
        print("using the lambda_max stored with the side branch: %.3f (calibrated %.3f)"
              % (float(trained_lambda), lambda_max))
        lambda_max = float(trained_lambda)

    # The network sees the raw 0..100 occupancy cost of the paired map, exactly as
    # the training data build does; the binary grid stays for collision checks.
    condition = dataset.condition_image(int(pair[0]))
    image = torch.as_tensor(condition).permute(2, 0, 1).unsqueeze(0)
    start = torch.tensor(gt_unit[[0]], dtype=torch.float32)
    goal = torch.tensor(gt_unit[[-1]], dtype=torch.float32)

    def provider(guide_unit: np.ndarray, device_name: str):
        seq, _ = regions_from_guide(guide_unit[0] * 5.0, blocked, adapter,
                                    stations=args.stations, on_invalid="copy_previous")
        if not seq.valid:
            raise RegionValidityError(
                "guide regions contain unverified copies: %s" % seq.diagnostics["unverified_regions"])
        A, bias, centre, mask = regions_to_unit_box(seq)
        print("  guide regions: overlaps %d, min area %.3f m^2, copied %d, min offset %.3f m" %
              (seq.diagnostics["overlap_count"], seq.diagnostics["overlap_area_min"],
               seq.diagnostics["copied_regions"], seq.min_offset))
        return A[None], bias[None], centre[None], mask[None]

    # The side branch is untrained, so inverse-map failures are expected here. They are
    # marked per sample and reported instead of silently continuing with unmapped
    # coordinates; pass on_inverse_failure="raise" to abort on the first failure.
    sampler = GaugeSampler(policy, lambda_max, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=device, on_inverse_failure="mark")
    started = time.time()
    try:
        result = sampler.sample(image=image, start=start, goal=goal,
                                region_provider=provider, seed=args.seed)
    except (NeuralIRISError, RegionValidityError) as exc:
        # An invalid guide region is a rejected sample, never a silently repaired one.
        print("sample rejected: the guide trajectory produced no usable safe regions")
        print("  %s: %s" % (type(exc).__name__, exc))
        return 1
    elapsed = time.time() - started
    trajectory = result["trajectory"][0]
    guide = None if result["guide"] is None else result["guide"][0]

    print("sampling %.1f s, log %s" % (elapsed, json.dumps(result["log"])))
    print("valid samples %s, inverse failures %d" % (result["valid"].tolist(), len(result["failures"])))
    print("trajectory range x [%.3f, %.3f] y [%.3f, %.3f]" %
          (trajectory[:, 0].min(), trajectory[:, 0].max(), trajectory[:, 1].min(), trajectory[:, 1].max()))
    print("finite:", bool(np.isfinite(trajectory).all()))
    if guide is not None:
        print("guide vs final mean |diff| %.4f" % float(np.abs(guide - trajectory).mean()))

    metrics = evaluate(trajectory[None], guide[None] if guide is not None else None,
                       result["regions"], blocked, gt_unit[0], gt_unit[-1])
    print("final gauge: min %.3f median %.3f max %.3f, inside %.1f%%, wall hits %d" %
          (metrics["gauge_min"], metrics["gauge_median"], metrics["gauge_max"],
           100.0 * metrics["inside_fraction"], metrics["wall_hits"]))
    print("start/goal error %.4f / %.4f, guide wall hits %d" %
          (metrics["start_error"], metrics["goal_error"], metrics["guide_wall_hits"]))

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "sampling.npz", trajectory=trajectory,
                        guide=guide if guide is not None else np.zeros((0, 2)),
                        lambda_max=lambda_max, steps=np.asarray(result["steps"], dtype=object))
    (args.out / "summary.json").write_text(json.dumps({
        "map": args.map, "traj": args.traj, "pair": list(map(str, pair)),
        "lambda_max": lambda_max, "seconds": elapsed,
        "log": result["log"], "steps": len(result["steps"]), "metrics": metrics,
    }, indent=2, default=str), encoding="utf-8")
    plot(args.out / "sampling.png", blocked, trajectory, guide,
         result["regions"], metrics)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
