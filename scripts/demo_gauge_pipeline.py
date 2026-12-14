"""End-to-end demo: guide trajectory -> 160 regions -> Gauge sampling.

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
from safety_diffusion.data.traj_map import wall_hits
from safety_diffusion.gauge import diffusion_schedule, gauge_values, phase_table
from safety_diffusion.models import GaugeDiPPERPolicy
from safety_diffusion.sampling import make_iris_adapter
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISError
from safety_diffusion.geometry.regions import RegionValidityError
from safety_diffusion.sampling.regions import regions_from_searched_guide, regions_to_unit_box
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
RESOLUTION_M = 0.1


def evaluate(trajectory: np.ndarray, guide, regions, blocked: np.ndarray,
             start_unit: np.ndarray, goal_unit: np.ndarray) -> dict:
    """Gauge margins, wall contacts and endpoint error of a sampled trajectory."""
    A, bias, centre, mask = regions
    g = gauge_values(trajectory, centre, A, bias, mask)
    world = (trajectory[0] + 1.0) * 5.0
    # One collision counter for the whole project: wall_hits() also counts points
    # that left the map, which the old inline check silently dropped.
    walls = wall_hits(blocked, world - 5.0)
    out = {
        "gauge_min": float(g.min()), "gauge_median": float(np.median(g)),
        "gauge_max": float(g.max()), "inside_fraction": float((g < 1.0).mean()),
        "wall_hits": int(walls),
        "start_error": float(np.linalg.norm(world[0] - (start_unit + 1.0) * 5.0)),
        "goal_error": float(np.linalg.norm(world[-1] - (goal_unit + 1.0) * 5.0)),
        "guide_wall_hits": 0,
        "path_length": float(np.linalg.norm(np.diff(world, axis=0), axis=1).sum()),
    }
    if guide is not None:
        metrics_guide = int(wall_hits(blocked, (guide[0] + 1.0) * 5.0 - 5.0))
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
    parser.add_argument("--stations", type=int, default=80)
    parser.add_argument("--side-checkpoint", type=Path, default=None,
                        help="trained Gauge side branch (gauge_side_branch.pt)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "gauge_demo")
    args = parser.parse_args()

    device = "cpu"
    dataset = MazeDataset()
    blocked, traj_m, pair = dataset.sample(args.map, args.traj)
    print(f"sample maze_{args.map} traj_{args.traj} -> map {pair[0]} ({pair[3]})")
    if pair[3] == "unresolved" or int(pair[2]) > 0:
        print("sample rejected: pairing status %r still has %d wall hits on map %d"
              % (pair[3], int(pair[2]), int(pair[0])))
        return 1

    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device=device)
    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=device)
    policy.eval()
    if args.side_checkpoint is not None:
        policy.load_side_branch(args.side_checkpoint)
        print("loaded side branch %s" % args.side_checkpoint)

    gt_unit = (np.asarray(traj_m) + 5.0) / 5.0 - 1.0
    print("schedule %s" % json.dumps(phase_table()))

    # The network sees the raw 0..100 occupancy cost of the paired map, exactly as
    # the training data build does; the binary grid stays for collision checks.
    condition = dataset.condition_image(int(pair[0]))
    image = torch.as_tensor(condition).permute(2, 0, 1).unsqueeze(0)
    start = torch.tensor(gt_unit[[0]], dtype=torch.float32)
    goal = torch.tensor(gt_unit[[-1]], dtype=torch.float32)

    def provider(guide_unit: np.ndarray, device_name: str):
        seq, _, info = regions_from_searched_guide(guide_unit[0], blocked, adapter,
                                                   stations=args.stations)
        if not seq.valid:
            raise RegionValidityError(
                "guide regions contain unverified copies: %s" % seq.diagnostics["unverified_regions"])
        A, bias, centre, mask = regions_to_unit_box(seq)
        print("  searched guide: %.2f m -> %.2f m, regions overlap %d, min area %.3f m^2, "
              "copied %d, min offset %.3f m" %
              (info["guide_length_m"], info["searched_length_m"], seq.diagnostics["overlap_count"],
               seq.diagnostics["overlap_area_min"], seq.diagnostics["copied_regions"], seq.min_offset))
        return A[None], bias[None], centre[None], mask[None]

    # Only the endpoint inverse maps can fail: the constrained loop never inverse-maps.
    # Failures are marked per sample and reported instead of silently continuing with
    # unmapped coordinates; pass on_inverse_failure="raise" to abort on the first one.
    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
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
                        steps=np.asarray(result["steps"], dtype=object))
    (args.out / "summary.json").write_text(json.dumps({
        "map": args.map, "traj": args.traj, "pair": list(map(str, pair)),
        "schedule": phase_table(), "seconds": elapsed,
        "log": result["log"], "steps": len(result["steps"]), "metrics": metrics,
    }, indent=2, default=str), encoding="utf-8")
    plot(args.out / "sampling.png", blocked, trajectory, guide,
         result["regions"], metrics)
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
