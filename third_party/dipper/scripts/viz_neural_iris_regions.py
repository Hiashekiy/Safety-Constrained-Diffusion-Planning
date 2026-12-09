"""Uniform station sampling + Neural-IRIS ellipses/regions on paired maze trajectories."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import eval_bridge_large as E
from traj_map import MapResolver
from maze_pilot.neural_iris_adapter import NeuralIRISAdapter
from maze_pilot.stations import fixed_count_stations, uniform_stations

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1
SAMPLES = [(0, 0), (4813, 0), (9776, 0), (3372, 0)]


def path_coverage(regs, pts, step=0.02):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(np.ceil(s[-1] / step)) + 1, 2)
    ss = np.linspace(0.0, s[-1], n)
    samp = np.stack([np.interp(ss, s, pts[:, 0]), np.interp(ss, s, pts[:, 1])], axis=1)
    covered = np.zeros(len(samp), dtype=bool)
    for r in regs:
        covered |= r.contains(samp)
    ds = s[-1] / (n - 1)
    gaps = []
    start = None
    for i, c in enumerate(covered):
        if not c and start is None:
            start = i
        elif c and start is not None:
            gaps.append((start, i))
            start = None
    if start is not None:
        gaps.append((start, n - 1))
    lens = [(b - a) * ds for a, b in gaps]
    big = [l for l in lens if l > 0.05]
    return s[-1], covered.mean(), big, samp, ss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spacing", type=float, default=1.0)
    ap.add_argument("--stations", type=int, default=90)
    ap.add_argument("--crop", type=float, default=2.0)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--out", default=str(E.ROOT.parent / "dipper" / "demo" / "bridge_viz" / "neural_iris_regions.png"))
    args = ap.parse_args()

    resolver = MapResolver(DATA)
    adapter = NeuralIRISAdapter(crop_m=args.crop, patch_size=args.patch)
    fig, axes = plt.subplots(2, 2, figsize=(15, 15))
    for ax, (mid, k) in zip(axes.ravel(), SAMPLES):
        map_used, hits_own, hits_used, status = resolver.resolve(mid, k)
        blocked = resolver.blocked(map_used)
        traj = resolver.traj(mid, k)
        pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
        st = fixed_count_stations(pts, args.stations) if args.stations > 0 else uniform_stations(pts, args.spacing)
        t0 = time.time()
        regs = adapter.infer(blocked, st, RES)
        infer_ms = (time.time() - t0) * 1e3
        length, frac, gaps, samp, ss = path_coverage(regs, pts)
        areas = np.array([r.area() for r in regs])
        polys = [Polygon(r.vertices) if r.vertices is not None and len(r.vertices) >= 3 else None for r in regs]
        overlaps = [polys[i].intersection(polys[i + 1]).area for i in range(len(polys) - 1)
                    if polys[i] is not None and polys[i + 1] is not None]
        print("maze_%s traj_%s -> map %s (%s) | stations=%d regions=%d | a med=%.2f b med=%.2f | area med=%.2f max=%.2f" % (
              mid, k, map_used, status, len(st), len(regs),
              np.median([r.a for r in regs]), np.median([r.b for r in regs]), np.median(areas), areas.max()))
        print("   path=%.2f m covered=%.2f%% gaps>5cm=%d (%s) | overlap med=%.3f min=%.3f zero=%d | station_cov=%.2f | %.0f ms" % (
              length, 100 * frac, len(gaps), np.round(gaps, 2).tolist()[:6],
              np.median(overlaps) if overlaps else float("nan"), min(overlaps) if overlaps else float("nan"),
              sum(1 for o in overlaps if o <= 1e-6), np.mean([r.station_covered for r in regs]), infer_ms))
        ax.imshow(blocked, cmap="Greys", extent=[0, 10, 10, 0], alpha=0.9)
        for r in regs:
            if r.vertices is not None and len(r.vertices) >= 3:
                ax.add_patch(plt.Polygon(r.vertices, closed=True, facecolor="tab:blue", alpha=0.22, edgecolor="tab:blue", lw=0.8))
        for i, r in enumerate(regs):
            th = np.linspace(0, 2 * np.pi, 120)
            ca, sa = np.cos(r.theta), np.sin(r.theta)
            xs = r.centre[0] + r.a * np.cos(th) * ca - r.b * np.sin(th) * sa
            ys = r.centre[1] + r.a * np.cos(th) * sa + r.b * np.sin(th) * ca
            ax.plot(xs, ys, color="tab:orange", lw=0.9, alpha=0.9)
        ax.plot(pts[:, 0], pts[:, 1], "--", color="tab:red", lw=1.2)
        ax.plot(st[:, 0], st[:, 1], "+", color="tab:red", ms=9, mew=1.6)
        ax.set_title("maze_%s traj_%s -> map %s (%s)\nstations=%d regions=%d, area med=%.2f m2, covered=%.2f%%, gaps=%d" % (
                     mid, k, map_used, status, len(st), len(regs), np.median(areas), 100 * frac, len(gaps)), fontsize=10)
        ax.set_xlim(0, 10); ax.set_ylim(10, 0)
    fig.suptitle("Neural-IRIS regions: %d uniform stations per trajectory, %.1f m x %.1f m crops resampled to %d px" % (
                 args.stations, args.crop, args.crop, args.patch), fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=110)
    print("saved", args.out)


if __name__ == "__main__":
    main()