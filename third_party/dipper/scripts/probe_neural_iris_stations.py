"""Probe: Neural-IRIS safe regions from 2 m crops along a uniformly sampled maze trajectory."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import eval_bridge_large as E
from traj_map import MapResolver
from maze_pilot.neural_iris_adapter import NeuralIRISAdapter

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1


def uniform_indices(pts, spacing_m):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    targets = np.arange(0.0, s[-1] + 1e-9, spacing_m)
    if targets[-1] < s[-1] - 1e-9:
        targets = np.append(targets, s[-1])
    idx = np.clip(np.searchsorted(s, targets), 1, len(s) - 1)
    return np.unique(np.concatenate([[0], idx, [len(s) - 1]])).astype(np.int64)


def blocked_fraction(reg, blocked, res):
    if reg.vertices is None or len(reg.vertices) < 3:
        return float("nan")
    lo = reg.vertices.min(axis=0)
    hi = reg.vertices.max(axis=0)
    xs = np.arange(lo[0], hi[0] + 1e-9, res * 0.5)
    ys = np.arange(lo[1], hi[1] + 1e-9, res * 0.5)
    gx, gy = np.meshgrid(xs + 0.5 * res * 0.5, ys + 0.5 * res * 0.5)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
    inside = reg.contains(pts)
    if not inside.any():
        return float("nan")
    ci = np.floor(pts[inside, 0] / res).astype(int)
    ri = np.floor(pts[inside, 1] / res).astype(int)
    ok = (ci >= 0) & (ci < blocked.shape[1]) & (ri >= 0) & (ri < blocked.shape[0])
    hit = np.zeros(len(ci), dtype=bool)
    hit[ok] = blocked[ri[ok], ci[ok]] > 0
    return float(hit.mean())


def main():
    resolver = MapResolver(DATA)
    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128)
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for j, (mid, k) in enumerate([(0, 0), (4813, 0)]):
        map_used, hits_own, hits_used, status = resolver.resolve(mid, k)
        blocked = resolver.blocked(map_used)
        traj = resolver.traj(mid, k)
        pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
        sel = uniform_indices(pts, 1.0)
        st = pts[sel]
        t0 = time.time()
        regs = adapter.infer(blocked, st, RES)
        dt = time.time() - t0
        areas = np.array([r.area() for r in regs])
        cov = np.mean([r.station_covered for r in regs])
        bad = [blocked_fraction(r, blocked, RES) for r in regs]
        print("maze_%s traj_%s map %s (%s) pts=%d stations=%d infer=%.2fs" % (mid, k, map_used, status, len(pts), len(sel), dt))
        print("  a_m med=%.2f max=%.2f | b_m med=%.2f | area med=%.2f max=%.2f | station_cov=%.2f | blocked_frac max=%.4f mean=%.4f" % (
            np.median([r.a for r in regs]), max(r.a for r in regs), np.median([r.b for r in regs]),
            np.median(areas), areas.max(), cov, np.nanmax(bad), np.nanmean(bad)))
        ax = axes[j]
        ax.imshow(blocked, cmap="Greys", extent=[0, 10, 10, 0], alpha=0.9)
        for r in regs:
            if r.vertices is not None and len(r.vertices) >= 3:
                ax.add_patch(plt.Polygon(r.vertices, closed=True, facecolor="tab:blue", alpha=0.25, edgecolor="tab:blue", lw=0.8))
        ax.plot(pts[:, 0], pts[:, 1], "--", color="tab:red", lw=1.2)
        ax.plot(st[:, 0], st[:, 1], "r+", ms=8)
        ax.set_title("maze_%s traj_%s -> map %s | stations=%d regions=%d area_med=%.2f" % (mid, k, map_used, len(st), len(regs), np.median(areas)))
    out = E.ROOT.parent / "dipper" / "demo" / "bridge_viz" / "neural_iris_stations.png"
    fig.tight_layout(); fig.savefig(out, dpi=120); print("saved", out)


if __name__ == "__main__":
    main()
