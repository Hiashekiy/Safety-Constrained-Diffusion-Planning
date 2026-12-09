"""Render bridged samples with the overlap lenses that make the chain explicit."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as MplPolygon

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_bridge_large as E  # noqa: E402

from ellipsenet.geometry.bridge import (  # noqa: E402
    BridgeConfig,
    _attach_coverage,
    _build_overlapping_chain,
    _deepest_interior_s,
    _first_interior_s,
    _select_attachment_seed,
    compute_cumulative_arclength,
    convex_intersection_area,
    exact_region_collision_free,
    interpolate_path,
    regions_from_polytopes,
)
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402

CHAIN_COLORS = ["limegreen", "darkturquoise", "magenta", "orange", "deepskyblue", "springgreen", "gold"]


def _originals_for(blocked: np.ndarray, pts: np.ndarray, res: float, cfg: BridgeConfig):
    adapter = PSEAdapter(resolution_m=res, device="cpu")
    chain = adapter.infer(blocked, pts)
    polys = build_polytopes(
        torch.as_tensor(chain.centres, dtype=torch.float32),
        torch.as_tensor(chain.a, dtype=torch.float32),
        torch.as_tensor(chain.b, dtype=torch.float32),
        torch.as_tensor(chain.theta, dtype=torch.float32),
        torch.as_tensor(blocked, dtype=torch.float32),
        float(res),
        region_margin_m=cfg.region_margin_m,
        max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m,
        refine=cfg.refine,
    )
    path_s = compute_cumulative_arclength(pts)
    originals = regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
    for reg in originals:
        reg.collision_free = exact_region_collision_free(reg, blocked, res)
    return originals, path_s


def _chains(blocked: np.ndarray, pts: np.ndarray, res: float, cfg: BridgeConfig):
    originals, path_s = _originals_for(blocked, pts, res, cfg)
    region_map = {r.polygon_id: r for r in originals}
    _, merged, gaps = _attach_coverage(originals, pts, path_s, cfg)
    next_id = [max((r.polygon_id for r in originals), default=-1) + 1]
    out = []
    for gap in gaps:
        if gap.is_endpoint_gap or not gap.left_polygon_ids or not gap.right_polygon_ids:
            continue
        left_block = max((m for m in merged if m.end_s <= gap.gap_start_s + 1e-4), key=lambda m: m.end_s)
        right_block = min((m for m in merged if m.start_s >= gap.gap_end_s - 1e-4), key=lambda m: m.start_s)
        left_reg, _sl, s_anchor_l = _select_attachment_seed(
            region_map, gap.left_polygon_ids, left_block, gap.gap_start_s, "left", pts, path_s, cfg
        )
        right_reg, _sr, s_anchor_r = _select_attachment_seed(
            region_map, gap.right_polygon_ids, right_block, gap.gap_end_s, "right", pts, path_s, cfg
        )
        if left_reg is None or right_reg is None:
            continue
        s_in = _deepest_interior_s(left_reg, pts, path_s, s_anchor_l, gap.gap_start_s, 1e-4)
        tgt = _first_interior_s(right_reg, pts, path_s, gap.gap_end_s, s_anchor_r, 1e-4)
        if s_in is None or tgt is None:
            continue
        regs, seeds, fails = _build_overlapping_chain(
            left_reg, s_in, tgt, pts, path_s, blocked, res, cfg, next_id,
            stop_region=right_reg, device="cpu",
        )
        seq = [left_reg] + list(regs) + [right_reg]
        areas = [convex_intersection_area(a, b)[0] for a, b in zip(seq[:-1], seq[1:])]
        out.append({"gap": gap, "seq": seq, "areas": areas, "fails": fails})
    return originals, path_s, out


def _panel(ax, blocked, res, pts, path_s, originals, chains, meta, pad=1.6):
    E._draw_map(ax, blocked, res)
    for reg in originals:
        if reg.vertices.shape[0] >= 3 and reg.collision_free:
            ax.add_patch(MplPolygon(reg.vertices, closed=True, facecolor="tab:blue",
                                    edgecolor="tab:blue", alpha=0.12, lw=0.9, zorder=2))
    ax.plot(pts[:, 0], pts[:, 1], color="#222222", lw=1.4, ls="--", zorder=6, label="original path")

    all_pts = [pts]
    min_area = float("inf")
    for ch in chains:
        seq, areas = ch["seq"], ch["areas"]
        for k, reg in enumerate(seq[1:-1]):
            c = CHAIN_COLORS[k % len(CHAIN_COLORS)]
            ax.add_patch(MplPolygon(reg.vertices, closed=True, facecolor=c, edgecolor="darkgreen",
                                    alpha=0.30, lw=1.3, zorder=4))
            if reg.seed_point is not None:
                ax.scatter([reg.seed_point[0]], [reg.seed_point[1]], marker="x", c="black", s=34, zorder=9)
                all_pts.append(np.asarray(reg.seed_point)[None])
        for (a, b), area in zip(zip(seq[:-1], seq[1:]), areas):
            min_area = min(min_area, float(area))
            _area2, poly = convex_intersection_area(a, b)
            poly = np.asarray(poly, dtype=np.float64)
            if poly.ndim == 2 and poly.shape[0] >= 3 and area > 1e-9:
                ax.add_patch(MplPolygon(poly, closed=True, facecolor="red", edgecolor="darkred",
                                        alpha=0.45, lw=0.8, hatch="///", zorder=5))
                cx, cy = poly.mean(axis=0)
                ax.text(cx, cy, f"{area:.2f}", fontsize=6.5, ha="center", va="center", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
                all_pts.append(poly)

    grid = np.vstack(all_pts)
    ax.set_xlim(float(grid[:, 0].min()) - pad, float(grid[:, 0].max()) + pad)
    ax.set_ylim(float(grid[:, 1].min()) - pad, float(grid[:, 1].max()) + pad)
    ax.set_title(meta, fontsize=9)
    ax.tick_params(labelsize=6)
    ax.set_aspect("equal", adjustable="box")


def _load_maze(mid: str):
    data_dir = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
    occu = data_dir / f"maze_occu_{mid}.png"
    trajs = sorted(data_dir.glob(f"maze_{mid}_traj_*.npy"))
    occ_raw = E.read_occupancy(occu)
    blocked = E.upsample_blocked(occ_raw, 2) if hasattr(E, "upsample_blocked") else None
    if blocked is None:
        blocked = np.asarray(occ_raw > 0, dtype=np.uint8)
    pts = np.asarray(np.load(trajs[0]), dtype=np.float64).T
    return blocked, pts, 0.25


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["maze", "sample"], default="sample")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--max", type=int, default=6)
    ap.add_argument("--out", default="demo/bridge_viz/bridge_chain_samples.png")
    args = ap.parse_args()

    cfg = BridgeConfig()
    jobs = []
    if args.kind == "sample":
        base = E.REPO_ROOT / "pathsafe_ellipse-3.0.0" / "ellipsenet" / "assets" / "sample_data" / "trajectories"
        ids = args.ids or [p.stem for p in sorted(base.glob("*.npz"))]
        for stem in ids:
            d = np.load(base / f"{stem}.npz", allow_pickle=True)
            res = round(float(json.loads(str(d["meta_json"]))["r_scene"]), 6)
            jobs.append((stem, np.asarray(d["occupancy"] > 0.5, dtype=np.uint8),
                         np.asarray(d["path_xy"], dtype=np.float64), res))
    else:
        for mid in (args.ids or ["5399", "7516", "9776", "3372", "365", "4813"]):
            blocked, pts, res = _load_maze(mid)
            jobs.append((f"maze_{mid}", blocked, pts, res))

    picked = []
    for stem, blocked, pts, res in jobs:
        originals, path_s, chains = _chains(blocked, pts, res, cfg)
        chains = [c for c in chains if len(c["seq"]) > 2 and not c["fails"]]
        if not chains:
            continue
        picked.append((stem, blocked, pts, res, originals, path_s, chains))
        if len(picked) >= args.max:
            break

    picked.sort(key=lambda t: -sum(len(c["seq"]) - 2 for c in t[6]))
    picked = picked[: args.max]

    if not picked:
        print("no bridged sample found")
        return 1

    cols = 2
    rows = int(np.ceil(len(picked) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.2 * cols, 6.6 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (stem, blocked, pts, res, originals, path_s, chains) in zip(axes, picked):
        n_br = sum(len(c["seq"]) - 2 for c in chains)
        min_area = min(min(c["areas"]) if c["areas"] else float("inf") for c in chains)
        meta = (f"{stem}\nbridged gaps={len(chains)}, bridge regions={n_br}, "
                f"min overlap={min_area:.3f} m2")
        _panel(ax, blocked, res, pts, path_s, originals, chains, meta)
    for ax in axes[len(picked):]:
        ax.axis("off")
    handles = [
        Line2D([], [], color="#222222", ls="--", lw=1.4, label="original path"),
        Patch(facecolor="tab:blue", alpha=0.25, edgecolor="tab:blue", label="original convex regions"),
        Patch(facecolor="limegreen", alpha=0.35, edgecolor="darkgreen", label="bridge regions (new)"),
        Patch(facecolor="red", alpha=0.45, edgecolor="darkred", hatch="///", label="pairwise overlap lens"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Bridge chains: every lens (hatched red, m2) is a real 2-D polygon intersection of neighbours",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    out = E.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}")
    for stem, _b, _p, _r, _o, _ps, chains in picked:
        for ch in chains:
            print(f"  {stem} gap {ch['gap'].gap_id} len={ch['gap'].gap_length:.3f} "
                  f"chain={len(ch['seq']) - 2} areas={[round(a, 4) for a in ch['areas']]} fails={ch['fails']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
