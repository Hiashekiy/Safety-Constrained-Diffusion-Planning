"""Run PathSafe-EllipseNet (v3) on 50 label trajectories from data_20230908-113959_10k_maps_100_traj."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from ellipsenet.evaluation.metrics import exact_trajectory  # noqa: E402
from ellipsenet.geometry.polytopes import build_polytopes, polygon_from_halfspaces  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402


def ellipse_xy(c, a, b, theta, m=72):
    t = np.linspace(0.0, 2.0 * np.pi, m)
    x = c[0] + a * np.cos(t) * np.cos(theta) - b * np.sin(t) * np.sin(theta)
    y = c[1] + a * np.cos(t) * np.sin(theta) + b * np.sin(t) * np.cos(theta)
    return x, y


def pick_samples(data_dir: Path, n_samples: int = 50, seed: int = 42):
    rng = np.random.default_rng(seed)
    pngs = sorted(data_dir.glob("maze_occu_*.png"))
    if len(pngs) < n_samples:
        raise RuntimeError(f"found only {len(pngs)} maps in {data_dir}")
    chosen_idx = rng.choice(len(pngs), size=len(pngs), replace=False)
    samples = []
    for idx in chosen_idx:
        mp = pngs[int(idx)]
        mid = mp.stem.split("maze_occu_")[1]
        trajs = sorted(data_dir.glob(f"maze_{mid}_traj_*.npy"))
        if not trajs:
            continue
        tp = trajs[int(rng.integers(0, len(trajs)))]
        arr = np.load(tp)
        if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] < 10:
            continue
        samples.append((mid, mp, tp))
        if len(samples) >= n_samples:
            break
    if len(samples) < n_samples:
        raise RuntimeError(f"only collected {len(samples)} valid samples")
    return samples


def run_eval(samples, res: float, up: int, station_step_m: float, device: str, build_regions: bool = True):
    adapter = PSEAdapter(resolution_m=res, device=device)
    rows = []
    for mid, mp, tp in samples:
        im = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
        blocked = (im >= 50).astype(np.uint8)
        if up > 1:
            blocked = np.repeat(np.repeat(blocked, up, axis=0), up, axis=1)

        traj = np.load(tp).T.astype(np.float64)  # (L, 2) in [-5, 5]
        px_col = (traj[:, 0] + 5.0) / 0.1
        px_row = (traj[:, 1] + 5.0) / 0.1
        if up > 1:
            px_col = px_col * up + 0.5 * (up - 1)
            px_row = px_row * up + 0.5 * (up - 1)
        pts_m = np.stack([px_col * res, px_row * res], axis=1)

        total_len = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
        n_pts = max(4, min(200, int(round(total_len / station_step_m)) + 1))
        pts_rs = arc_length_resample(pts_m, n_pts)

        t0 = time.perf_counter()
        chain = adapter.infer(blocked, pts_rs)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        ex = exact_trajectory(chain.centres, chain.a, chain.b, chain.theta, blocked, res, rho_max=0.85)
        reg_ok_rate = None
        reg_full_rate = None
        polygons = None
        if build_regions:
            polys = build_polytopes(
                torch.as_tensor(chain.centres, device=device, dtype=torch.float32),
                torch.as_tensor(chain.a, device=device, dtype=torch.float32),
                torch.as_tensor(chain.b, device=device, dtype=torch.float32),
                torch.as_tensor(chain.theta, device=device, dtype=torch.float32),
                torch.as_tensor(blocked, device=device, dtype=torch.float32),
                float(res),
                window_margin_m=3.0,
            )
            r_ok = np.logical_and(polys.converged.cpu().numpy(), polys.centre_ok.cpu().numpy())
            r_full = np.logical_and(polys.converged.cpu().numpy(), polys.feasible.cpu().numpy())
            reg_ok_rate = float(r_ok.mean())
            reg_full_rate = float(r_full.mean())
            polygons = [polygon_from_halfspaces(*polys.planes(k)) for k in range(len(chain))]

        safe = ex["safe"]
        pair_ok = ex["pair_ok"]
        corridor_ok = bool(np.all(safe) and (len(pair_ok) == 0 or np.all(pair_ok)))
        areas = np.pi * chain.a * chain.b
        rows.append({
            "maze_id": mid,
            "traj_file": tp.name,
            "raw_points": int(len(traj)),
            "n_ellipses": int(len(chain)),
            "path_len_m": round(total_len, 2),
            "safe_rate": float(safe.mean()),
            "collision_rate": float(1.0 - safe.mean()),
            "center_blocked_rate": float(ex["center_blocked"].mean()),
            "continuity_rate": float(pair_ok.mean()) if len(pair_ok) else 1.0,
            "corridor_success": corridor_ok,
            "border_violation_rate": float(ex["border"].mean()) if len(ex["border"]) else 0.0,
            "area_p50_m2": float(np.median(areas)),
            "a_p50_m": float(np.median(chain.a)),
            "b_p50_m": float(np.median(chain.b)),
            "crowd_mean": float(np.mean(ex["pair_crowd"])) if len(ex["pair_crowd"]) else 0.0,
            "regions_ok_rate": reg_ok_rate,
            "regions_full_rate": reg_full_rate,
            "infer_ms": round(infer_ms, 2),
            # for plotting
            "_blocked": blocked,
            "_path": pts_rs,
            "_chain": chain,
            "_safe": safe,
            "_polygons": polygons,
            "_res": res,
        })
    return rows


def render_grid_page(rows, out_path: Path, title: str, show_regions: bool = True, ncols: int = 5):
    n = len(rows)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")

    from matplotlib.patches import Polygon as MplPoly
    for ax, r in zip(axes.ravel(), rows):
        blk = r["_blocked"]
        res = r["_res"]
        H, W = blk.shape
        extent = (-0.5 * res, (W - 0.5) * res, (H - 0.5) * res, -0.5 * res)
        ax.imshow(1.0 - blk, cmap="gray", vmin=0.0, vmax=1.0, origin="upper", extent=extent)

        if show_regions and r["_polygons"] is not None:
            for poly in r["_polygons"]:
                if poly is not None and len(poly) >= 3:
                    ax.add_patch(MplPoly(poly, closed=True, facecolor="tab:orange", alpha=0.14, edgecolor="tab:orange", lw=0.5))

        chain = r["_chain"]
        safe = r["_safe"]
        for k in range(len(chain)):
            ex, ey = ellipse_xy(chain.centres[k], chain.a[k], chain.b[k], chain.theta[k])
            color = "tab:green" if safe[k] else "tab:red"
            ax.plot(ex, ey, color=color, lw=0.85, alpha=0.85)

        p = r["_path"]
        ax.plot(p[:, 0], p[:, 1], color="tab:blue", lw=1.3, zorder=4)
        ax.scatter([p[0, 0]], [p[0, 1]], c="lime", edgecolors="black", lw=0.4, s=14, zorder=5)
        ax.scatter([p[-1, 0]], [p[-1, 1]], c="gold", edgecolors="black", lw=0.4, s=14, zorder=5)
        ax.set_xlim(-0.5 * res, (W - 0.5) * res)
        ax.set_ylim((H - 0.5) * res, -0.5 * res)
        ax.set_title(
            f"maze_{r['maze_id']} (N={r['n_ellipses']})\nsafe={r['safe_rate']:.2f} cont={r['continuity_rate']:.2f}",
            fontsize=8,
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def render_summary_plot(rows, out_path: Path, title: str):
    safe_rates = [r["safe_rate"] for r in rows]
    cont_rates = [r["continuity_rate"] for r in rows]
    areas = [r["area_p50_m2"] for r in rows]
    n_ell = [r["n_ellipses"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    axes[0].hist(safe_rates, bins=np.linspace(0.5, 1.0, 21), color="tab:green", alpha=0.8, edgecolor="black")
    axes[0].axvline(np.mean(safe_rates), color="red", ls="--", lw=1.5, label=f"mean={np.mean(safe_rates):.3f}")
    axes[0].set_title("Per-Trajectory Exact Safety Rate (50 samples)")
    axes[0].set_xlabel("exact safe fraction")
    axes[0].set_ylabel("count")
    axes[0].legend()

    axes[1].hist(cont_rates, bins=np.linspace(0.8, 1.0, 21), color="tab:blue", alpha=0.8, edgecolor="black")
    axes[1].axvline(np.mean(cont_rates), color="red", ls="--", lw=1.5, label=f"mean={np.mean(cont_rates):.3f}")
    axes[1].set_title("Adjacent Pair Continuity (rho <= 0.85)")
    axes[1].set_xlabel("continuity rate")
    axes[1].legend()

    axes[2].scatter(n_ell, safe_rates, c=areas, cmap="viridis", s=36, edgecolors="black", lw=0.4)
    cbar = fig.colorbar(axes[2].collections[0], ax=axes[2])
    cbar.set_label("median area (m^2)")
    axes[2].set_title("Safety vs Station Count (colored by area)")
    axes[2].set_xlabel("num ellipses N")
    axes[2].set_ylabel("exact safe fraction")
    axes[2].grid(alpha=0.3)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "demo" / "ellipsenet_50")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = pick_samples(args.data_dir, args.n, args.seed)
    print(f"picked {len(samples)} samples from {args.data_dir}")

    # Primary run: 200x200 (2x upsampled) at res=0.25 m/px (corridor width = 5.0m, matching PSENet [0.5, 6.0]m range)
    rows_200 = run_eval(samples, res=0.25, up=2, station_step_m=1.0, device=args.device, build_regions=True)
    # Control 1: native 100x100 at res=0.5 m/px (same 50m x 50m physical scene)
    rows_100_05 = run_eval(samples, res=0.5, up=1, station_step_m=1.0, device=args.device, build_regions=False)
    # Control 2: native 100x100 at res=0.1 m/px (DiPPeR's original 10m x 10m scale, where corridor=1.0m vs b_min=0.5m)
    rows_100_01 = run_eval(samples, res=0.1, up=1, station_step_m=0.25, device=args.device, build_regions=False)

    def summarize(tag, rows):
        tot_ell = sum(r["n_ellipses"] for r in rows)
        safe_ell = sum(int(round(r["safe_rate"] * r["n_ellipses"])) for r in rows)
        cont_mean = float(np.mean([r["continuity_rate"] for r in rows]))
        succ = sum(1 for r in rows if r["corridor_success"])
        area_p50 = float(np.median([r["area_p50_m2"] for r in rows]))
        a_p50 = float(np.median([r["a_p50_m"] for r in rows]))
        b_p50 = float(np.median([r["b_p50_m"] for r in rows]))
        crowd = float(np.mean([r["crowd_mean"] for r in rows]))
        ms = float(np.median([r["infer_ms"] for r in rows]))
        out = {
            "tag": tag,
            "trajectories": len(rows),
            "total_ellipses": tot_ell,
            "exact_safe_rate": round(safe_ell / tot_ell, 4),
            "exact_collision_rate": round(1.0 - safe_ell / tot_ell, 4),
            "traj_safe_mean": round(float(np.mean([r["safe_rate"] for r in rows])), 4),
            "continuity_mean": round(cont_mean, 4),
            "corridor_success_rate": round(succ / len(rows), 4),
            "corridor_success_count": f"{succ}/{len(rows)}",
            "area_p50_m2": round(area_p50, 2),
            "a_p50_m": round(a_p50, 2),
            "b_p50_m": round(b_p50, 2),
            "crowd_mean": round(crowd, 3),
            "infer_ms_p50": round(ms, 2),
        }
        if rows[0]["regions_ok_rate"] is not None:
            out["regions_ok_mean"] = round(float(np.mean([r["regions_ok_rate"] for r in rows])), 4)
            out["regions_full_mean"] = round(float(np.mean([r["regions_full_rate"] for r in rows])), 4)
        return out

    summaries = [
        summarize("200x200_res0.25", rows_200),
        summarize("100x100_res0.50", rows_100_05),
        summarize("100x100_res0.10", rows_100_01),
    ]
    for s in summaries:
        print(json.dumps(s, ensure_ascii=False))

    # Save CSV for primary run
    csv_fields = [k for k in rows_200[0].keys() if not k.startswith("_")]
    with open(args.out_dir / "per_trajectory.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for r in rows_200:
            w.writerow({k: r[k] for k in csv_fields})

    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    # Render 2 pages of 25 samples (50 total!) + summary distribution figure
    render_grid_page(rows_200[:25], args.out_dir / "grid_1_to_25.png",
                     "PathSafe-EllipseNet v3 on 50 DiPPeR Dataset Samples (1-25, 200x200 @ 0.25 m/px)",
                     show_regions=True, ncols=5)
    render_grid_page(rows_200[25:], args.out_dir / "grid_26_to_50.png",
                     "PathSafe-EllipseNet v3 on 50 DiPPeR Dataset Samples (26-50, 200x200 @ 0.25 m/px)",
                     show_regions=True, ncols=5)
    render_summary_plot(rows_200, args.out_dir / "summary_metrics.png",
                        "PathSafe-EllipseNet v3 over 50 Held-Out DiPPeR Maze Trajectories (0.25 m/px)")
    print(f"outputs written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
