"""End-to-end demo: network guide -> field-guided search -> regions -> constrained sampling.

The guide comes from the sampler's own first 20 denoising steps, so nothing here
reads the labelled trajectory except for scoring. The searched path replaces the
guide when the regions are built, which is what makes the pipeline testable
without a ground-truth path.

    $env:PYTHONPATH="src"; & $py scripts\demo_safe_guide_pipeline.py --map 233 --traj 14
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
from safety_diffusion.sampling.ray_iris_adapter import make_iris_adapter
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box
from safety_diffusion.sampling.safe_guide import (inflate_occupancy, search_safe_path,
                                                 simplify_path, smooth_path)
from safety_diffusion.training import GaugeSampler

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"
SIDE = ROOT / "outputs/gauge_train_160c_s0p1/gauge_side_branch.pt"
RESOLUTION_M = 0.1


def to_metres(points: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) + 1.0) * 5.0


def pair_seed(mid: int, traj: int, draw: int) -> int:
    return 100003 * (draw + 1) + 7919 * int(mid) + int(traj)


def segment_hits(blocked: np.ndarray, metres_shifted: np.ndarray) -> int:
    total = 0
    for i in range(metres_shifted.shape[0] - 1):
        a, b = metres_shifted[i], metres_shifted[i + 1]
        n = max(int(np.ceil(float(np.linalg.norm(b - a)) / 0.01)), 1)
        pts = a[None, :] + (b - a)[None, :] * np.linspace(0.0, 1.0, n + 1)[:, None]
        total += int(wall_hits(blocked, pts))
    return total


def inside_fraction(points: np.ndarray, regions) -> float:
    """Fraction of decoded points that satisfy their own region's halfspaces."""
    A, bias, centre, mask = regions
    A = np.asarray(A, dtype=np.float64)
    if A.shape[0] != np.asarray(points).shape[0]:
        return float("nan")
    values = gauge_values(np.asarray(points, dtype=np.float64), np.asarray(centre),
                          A, np.asarray(bias), np.asarray(mask))
    return float((values < 1.0).mean())


def final_g_median(points: np.ndarray, regions) -> float:
    """Median Gauge value g of the decoded points against their own regions."""
    A, bias, centre, mask = regions
    A = np.asarray(A, dtype=np.float64)
    if A.shape[0] != np.asarray(points).shape[0]:
        return float("nan")
    values = gauge_values(np.asarray(points, dtype=np.float64), np.asarray(centre),
                          A, np.asarray(bias), np.asarray(mask))
    return float(np.median(values))


def parse_pairs(text: str, mid: int, traj: int):
    """'213:58,200:3' -> [(213, 58), (200, 3)]; empty text falls back to --map/--traj."""
    if not text.strip():
        return [(int(mid), int(traj))]
    pairs = []
    for piece in text.split(","):
        piece = piece.strip()
        if not piece:
            continue
        left, right = piece.split(":")
        pairs.append((int(left), int(right)))
    return pairs


def run_pair(args, mid: int, traj: int, policy) -> dict:
    sample = load_sample(sample_path(args.cache_dir, mid, traj))
    blocked = np.asarray(sample.blocked)
    occupancy = np.asarray(sample.occupancy)
    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device="cpu")

    image = torch.as_tensor(occupancy.transpose(2, 0, 1)).unsqueeze(0).float()
    start = torch.tensor(np.asarray(sample.start)[None], dtype=torch.float32)
    goal = torch.tensor(np.asarray(sample.goal)[None], dtype=torch.float32)
    seed = pair_seed(mid, traj, args.draw)
    trace = {}

    def provider(guide_unit: np.ndarray, device_name: str):
        guide = np.asarray(guide_unit[0], dtype=np.float64)
        path_m, info = search_safe_path(blocked, guide, inflation_cells=args.inflation,
                                        clearance_beta=args.clearance_beta,
                                        alpha=args.alpha)
        # corner-cut the grid staircase, then drop the collinear points DP leaves behind
        smoothed = simplify_path(smooth_path(path_m, iterations=3), tolerance_m=0.05)
        seq, stations_m = regions_from_guide(smoothed - 5.0, blocked, adapter,
                                            stations=args.stations, on_invalid="copy_previous")
        A, bias, centre, mask = regions_to_unit_box(seq)
        margins = np.asarray(seq.radius, dtype=np.float64)
        margins = margins[np.isfinite(margins)]
        trace.update({"search": info, "guide": guide, "path_m": path_m,
                      "smoothed_m": smoothed, "stations_m": stations_m,
                      "regions": (A, bias, centre, mask),
                      "radius_median_m": float(np.median(margins)) if margins.size else float("nan"),
                      "valid": bool(seq.valid),
                      "diagnostics": {k: (v if isinstance(v, (int, float, str)) else str(v))
                                      for k, v in seq.diagnostics.items()}})
        return A[None], bias[None], centre[None], mask[None]

    sampler = GaugeSampler(policy, alphas_cumprod=diffusion_schedule()["alphas_cumprod"],
                           device=args.device, on_inverse_failure="mark")
    started = time.time()
    result = sampler.sample(image=image, start=start, goal=goal, region_provider=provider,
                            seed=seed)
    elapsed = time.time() - started

    final = np.asarray(result["trajectory"][0], dtype=np.float64)
    gt = np.asarray(sample.gt_trajectory, dtype=np.float64)
    guide = trace["guide"]
    metrics = {
        "seed": seed,
        "seconds": round(elapsed, 1),
        "final_ade_m": float(np.linalg.norm(to_metres(final) - to_metres(gt), axis=1).mean()),
        "final_crease_m": float(np.linalg.norm(np.diff(final, n=2, axis=0), axis=1).mean() * 5.0),
        "gt_crease_m": float(np.linalg.norm(np.diff(gt, n=2, axis=0), axis=1).mean() * 5.0),
        "final_wall_hits_segments": segment_hits(blocked, to_metres(final) - 5.0),
        "guide_ade_m": float(np.linalg.norm(to_metres(guide) - to_metres(gt), axis=1).mean()),
        "guide_wall_hits_segments": segment_hits(blocked, to_metres(guide) - 5.0),
        "inside_fraction": inside_fraction(final, trace["regions"]),
        "final_g_median": final_g_median(final, trace["regions"]),
        "search": trace["search"],
        "regions_valid": trace["valid"],
        "region_area_median_m2": float(trace["diagnostics"]["original_area_median"]),
        "region_radius_median_m": trace["radius_median_m"],
        "region_min_offset_m": float(trace["diagnostics"]["min_offset"]),
    }

    inflated = inflate_occupancy(blocked, args.inflation)
    clearance_band = (inflated > 0) & (blocked == 0)
    path_m, smoothed_m = trace["path_m"], trace["smoothed_m"]
    stations_m = trace["stations_m"]
    guide_m = to_metres(guide)
    final_m = to_metres(final)
    gt_m = to_metres(gt)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    for ax in axes:
        ax.imshow(blocked.astype(float), origin="lower", extent=[0, 10, 0, 10],
                  cmap="gray_r", vmin=0.0, vmax=1.0)
        ax.imshow(np.where(clearance_band, 1.0, np.nan), origin="lower", extent=[0, 10, 0, 10],
                  cmap="Reds", alpha=0.20, vmin=0.0, vmax=1.0)
    ax = axes[0]
    ax.plot(gt_m[:, 0], gt_m[:, 1], color="tab:blue", lw=2.0, label="dataset trajectory")
    ax.plot(guide_m[:, 0], guide_m[:, 1], color="tab:orange", lw=1.2, ls="--",
            label="network guide $\\hat{x}_0$ (t=80)")
    ax.plot(path_m[:, 0], path_m[:, 1], color="tab:purple", lw=1.0, alpha=0.8,
            label="searched grid path")
    ax.plot(final_m[:, 0], final_m[:, 1], color="tab:green", lw=1.8,
            label="constrained sample")
    ax.scatter(gt_m[0, 0], gt_m[0, 1], marker="o", s=40, color="tab:blue", zorder=6)
    ax.scatter(gt_m[-1, 0], gt_m[-1, 1], marker="*", s=90, color="tab:blue", zorder=6)
    ax.set_title("maze_%d traj_%d: guide %.2f m / %d wall hits, final %.2f m / %d, "
                 "inside %.0f%%, crease %.3f m, g median %.2f"
                 % (mid, traj, metrics["guide_ade_m"], metrics["guide_wall_hits_segments"],
                    metrics["final_ade_m"], metrics["final_wall_hits_segments"],
                    100.0 * metrics["inside_fraction"], metrics["final_crease_m"],
                    metrics["final_g_median"]), fontsize=9)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=7)
    ax.tick_params(labelsize=7)

    ax = axes[1]
    region_A, region_bias, region_centre, region_mask = trace["regions"]
    for i in range(0, len(stations_m), max(int(args.every), 1)):
        index = min(2 * i, region_A.shape[0] - 1)
        keep = np.asarray(region_mask)[index].astype(bool)
        if not keep.any():
            continue
        try:
            poly = vertices_from_halfspaces(np.asarray(region_A)[index][keep],
                                            np.asarray(region_bias)[index][keep],
                                            np.asarray(region_centre)[index])
        except Exception:
            continue
        xy = to_metres(poly)
        ax.add_patch(MplPolygon(xy, closed=True, facecolor="tab:green", alpha=0.18,
                                edgecolor="darkgreen", linewidth=0.8))
    ax.plot(smoothed_m[:, 0], smoothed_m[:, 1], color="tab:purple", lw=1.4,
            label="smoothed safe path")
    ax.scatter(stations_m[:, 0], stations_m[:, 1], s=8, color="tab:purple",
               label="%d stations" % len(stations_m))
    ax.plot(gt_m[:, 0], gt_m[:, 1], color="tab:blue", lw=1.6, label="dataset trajectory")
    ax.plot(final_m[:, 0], final_m[:, 1], color="tab:green", lw=1.6, label="constrained sample")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.set_title("searched path, stations and every %dth region (red band = %.1f m clearance)"
                 % (max(int(args.every), 1), RESOLUTION_M * args.inflation), fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    ax.tick_params(labelsize=7)

    fig.suptitle("field-guided safe guide: search on the %.1f m inflated map, then regions, then sampling"
                 % (RESOLUTION_M * args.inflation), fontsize=11)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.88, bottom=0.06, wspace=0.13)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / ("safe_guide_maze_%d_traj_%d.png" % (mid, traj))
    staging = path.with_name(path.name + ".tmp.png")
    fig.savefig(staging, dpi=150)
    staging.replace(path)
    (args.out / ("safe_guide_maze_%d_traj_%d.json" % (mid, traj))).write_text(
        json.dumps({"metrics": metrics, "diagnostics": trace["diagnostics"]}, indent=2,
                   ensure_ascii=False, default=str), encoding="utf-8")
    print("wrote", path, flush=True)
    metrics["map"] = mid
    metrics["traj"] = traj
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=int, default=233)
    parser.add_argument("--traj", type=int, default=14)
    parser.add_argument("--pairs", default="",
                        help="mid:traj,mid:traj; overrides --map/--traj and writes summary.json")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/sample_cache_160c")
    parser.add_argument("--side-checkpoint", type=Path, default=SIDE)
    parser.add_argument("--inflation", type=int, default=3)
    parser.add_argument("--clearance-beta", type=float, default=0.0,
                        help="obstacle-clearance weight of the guidance search; 0 disables it")
    parser.add_argument("--alpha", type=float, default=0.0,
                        help="goal-distance weight of the guidance search; 0 keeps only the field")
    parser.add_argument("--stations", type=int, default=80)
    parser.add_argument("--draw", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--every", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/safe_guide_demo")
    args = parser.parse_args()

    policy = GaugeDiPPERPolicy.from_checkpoint(CHECKPOINT, device=args.device)
    policy.eval()
    policy.load_side_branch(args.side_checkpoint)
    policy.to(args.device)

    rows = []
    for mid, traj in parse_pairs(args.pairs, args.map, args.traj):
        rows.append(run_pair(args, mid, traj, policy))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "search"},
                         indent=2, ensure_ascii=False, default=str), flush=True)

    if len(rows) > 1:
        args.out.mkdir(parents=True, exist_ok=True)
        summary = args.out / "summary.json"
        staging = summary.with_name(summary.name + ".tmp")
        staging.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str),
                           encoding="utf-8")
        staging.replace(summary)
        print("wrote", summary, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
