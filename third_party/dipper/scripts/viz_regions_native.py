"""Visualize the convex regions produced by the current PSE pipeline at native 0.1 m scale."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Polygon as MplPolygon  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_bridge_large as E  # noqa: E402
from traj_map import MapResolver  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402
from maze_pilot.stations import select_stations  # noqa: E402
from maze_pilot.regions import endpoint_regions  # noqa: E402
from ellipsenet.geometry.bridge import (  # noqa: E402
    BridgeConfig,
    _attach_coverage,
    compute_cumulative_arclength,
    regions_from_polytopes,
)
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1


def load(mid: str, k: int, resolver: MapResolver):
    """Load one trajectory together with the map it was actually planned on."""
    map_used, hits_own, hits_used, status = resolver.resolve(int(mid), k)
    blocked = resolver.blocked(map_used)
    traj = resolver.traj(int(mid), k)
    pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
    return blocked, pts, (map_used, hits_own, hits_used, status)


def build(blocked: np.ndarray, pts: np.ndarray, cfg: BridgeConfig, polygon_scale):
    adapter = PSEAdapter(resolution_m=RES, device="cpu")
    sel = (np.arange(pts.shape[0]) if polygon_scale is None
           else select_stations(pts, blocked, RES, polygon_scale=polygon_scale))
    st = pts[sel]
    ch = adapter.infer(blocked, st)
    polys = build_polytopes(
        __import__("torch").as_tensor(ch.centres, dtype=__import__("torch").float32),
        __import__("torch").as_tensor(ch.a, dtype=__import__("torch").float32),
        __import__("torch").as_tensor(ch.b, dtype=__import__("torch").float32),
        __import__("torch").as_tensor(ch.theta, dtype=__import__("torch").float32),
        __import__("torch").as_tensor(blocked, dtype=__import__("torch").float32),
        RES,
        region_margin_m=cfg.region_margin_m,
        max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m,
        radius_cap_m=cfg.region_radius_m,
        refine=cfg.refine,
    )
    st_s = compute_cumulative_arclength(st)
    regs = regions_from_polytopes(polys, seed_points=st, path_s=st_s, is_bridge=False)
    path_s = compute_cumulative_arclength(pts)      # coverage on the full trajectory
    regs = regs + endpoint_regions(
        [pts[0], pts[-1]], blocked, RES,
        region_margin_m=cfg.region_margin_m,
        window_margin_m=cfg.window_margin_m,
        region_radius_m=cfg.region_radius_m,
        id_offset=len(regs),
        path_s=[0.0, float(path_s[-1])],
    )
    _, merged, gaps = _attach_coverage(regs, pts, path_s, cfg)
    return ch, regs, merged, gaps, path_s, sel


def draw(ax, blocked, pts, ch, regs, gaps, path_s, title):
    ax.imshow(blocked, cmap="Greys", extent=[0, blocked.shape[1] * RES, blocked.shape[0] * RES, 0],
              alpha=0.85, zorder=1)
    n = len(regs)
    cmap = plt.get_cmap("viridis")
    for i, r in enumerate(regs):
        if r.vertices.shape[0] < 3:
            continue
        if not getattr(r, "collision_free", True):
            continue                      # the pipeline never uses these; do not paint them
        ax.add_patch(MplPolygon(r.vertices, closed=True, facecolor=cmap(i / max(1, n - 1)),
                                edgecolor="black", alpha=0.28, lw=0.8, zorder=3))
    ax.plot(pts[:, 0], pts[:, 1], color="crimson", lw=1.6, ls="--", zorder=6, label="trajectory")
    ax.scatter(ch.centres[:, 0], ch.centres[:, 1], s=14, c="white", edgecolors="black",
               linewidths=0.5, zorder=7, label="ellipse centres")
    for g in gaps:
        s = np.linspace(g.gap_start_s, g.gap_end_s, 40)
        idx = np.clip(np.searchsorted(path_s, s), 1, len(pts) - 1)
        seg = pts[idx]
        ax.plot(seg[:, 0], seg[:, 1], color="blue", lw=3.0, alpha=0.8, zorder=8)
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, blocked.shape[1] * RES)
    ax.set_ylim(blocked.shape[0] * RES, 0)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*", default=["0", "4813", "9776", "3372"])
    ap.add_argument("--out", default="demo/bridge_viz/regions_native.png")
    ap.add_argument("--traj-index", type=int, default=0)
    ap.add_argument("--region-radius", type=float, default=1.0,
                    help="half-extent of the square a region is confined to [m]; "
                         "1.0 means a 2 m x 2 m box")
    ap.add_argument("--station-polygon-scale", type=float, default=0.4,
                    help="LiDAR polygon scale of the plan-5 station walk; smaller means denser")
    ap.add_argument("--no-sampling", action="store_true",
                    help="build one region per stored trajectory point (5 cm spacing)")
    args = ap.parse_args()
    cfg = BridgeConfig(region_radius_m=args.region_radius)
    resolver = MapResolver(DATA)

    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    axes = axes.ravel()
    for ax, mid in zip(axes, args.ids):
        blocked, pts, pair = load(mid, args.traj_index, resolver)
        map_used, hits_own, hits_used, status = pair
        scale = None if args.no_sampling else args.station_polygon_scale
        ch, regs, merged, gaps, path_s, sel = build(blocked, pts, cfg, scale)
        gaps_m = np.diff(path_s[sel])
        spacing = float(np.median(gaps_m)) if gaps_m.size else 0.0
        uncovered = sum(g.gap_length for g in gaps)
        total = float(path_s[-1])
        title = (f"maze_{mid} traj_{args.traj_index} -> map {map_used} ({status}, "
                 f"wall hits {hits_used})\n"
                 f"{sel.size} stations @ {spacing:.2f} m -> {len(regs)} regions | "
                 f"{total:.1f} m path, {uncovered:.2f} m uncovered "
                 f"({(1 - uncovered / total) * 100:.1f}% covered)")
        print(f"  region box = 2 x {args.region_radius:.2f} m across "
              f"(half-extent {args.region_radius:.2f} m)")
        over = int((np.maximum(ch.a, ch.b) > args.region_radius).sum())
        draw(ax, blocked, pts, ch, regs, gaps, path_s, title)
        if over:
            print(f"  WARNING {over} ellipses exceed the {args.region_radius} m radius cap")
        print(f"maze_{mid} traj_{args.traj_index} -> map {map_used} ({status}, own hits {hits_own}, "
              f"used hits {hits_used}): stations={sel.size} spacing={spacing:.2f} m "
              f"regions={len(regs)} covered={(1 - uncovered / total) * 100:.2f}% gaps={len(gaps)} "
              f"area_med={np.median([r.area for r in regs]):.2f} m2 "
              f"area_max={max(r.area for r in regs):.2f} m2")
    handles = [Patch(facecolor="#3b528b", alpha=0.4, edgecolor="black", label="convex region"),
               plt.Line2D([], [], color="crimson", ls="--", lw=1.6, label="trajectory"),
               plt.Line2D([], [], color="blue", lw=3, label="uncovered segment")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Convex regions from the current trajectory pipeline (native 0.1 m grid)", fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    out = E.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
