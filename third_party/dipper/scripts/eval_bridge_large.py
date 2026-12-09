"""Large-scale Stage C evaluation & Stage D visualization for convex corridor bridging."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:  # optional: PIL reads the same PNG maps
    cv2 = None
from PIL import Image

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(REPO_ROOT / "src"))

from ellipsenet.geometry.bridge import (  # noqa: E402
    BridgeConfig,
    BridgeResult,
    ConvexRegion,
    bridge_disconnected_corridors,
    compute_cumulative_arclength,
    convex_intersection_area,
    interpolate_path,
    regions_from_polytopes,
)
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.stations import select_stations  # noqa: E402
from maze_pilot.regions import endpoint_regions  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from traj_map import MapResolver  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402


def pick_maze_samples(data_dir: Path, n_samples: int = 200, seed: int = 42) -> List[Tuple[str, Path, Path]]:
    rng = np.random.default_rng(seed)
    occ_map: Dict[str, Path] = {}
    traj_map: Dict[str, List[Path]] = {}
    with os.scandir(data_dir) as it:
        for entry in it:
            name = entry.name
            if name.startswith("maze_occu_") and name.endswith(".png"):
                mid = name[len("maze_occu_"):-len(".png")]
                occ_map[mid] = Path(entry.path)
            elif name.startswith("maze_") and "_traj_" in name and name.endswith(".npy"):
                mid = name[len("maze_"):name.index("_traj_")]
                traj_map.setdefault(mid, []).append(Path(entry.path))
    mids = sorted(occ_map.keys())
    if len(mids) < n_samples:
        raise RuntimeError(f"found only {len(mids)} maps in {data_dir}")
    chosen_idx = rng.choice(len(mids), size=len(mids), replace=False)
    samples: List[Tuple[str, Path, Path]] = []
    for idx in chosen_idx:
        mid = mids[int(idx)]
        trajs = sorted(traj_map.get(mid, []))
        if not trajs:
            continue
        tp = trajs[int(rng.integers(0, len(trajs)))]
        arr = np.load(tp)
        if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] < 10:
            continue
        samples.append((mid, occ_map[mid], tp))
        if len(samples) >= n_samples:
            break
    if len(samples) < n_samples:
        raise RuntimeError(f"only collected {len(samples)} valid samples")
    return samples


def read_occupancy(path: Path) -> np.ndarray:
    """Read an occupancy PNG with OpenCV when available, otherwise with PIL."""
    if cv2 is not None:
        return cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    arr = np.asarray(Image.open(path))
    return arr[..., 0] if arr.ndim == 3 else arr


def eval_one(
    sample_id: str,
    blocked: np.ndarray,
    pts_rs: np.ndarray,
    res: float,
    adapter: PSEAdapter,
    cfg: BridgeConfig,
    device: str,
) -> Dict[str, object]:
    chain = adapter.infer(blocked, pts_rs)
    polys = build_polytopes(
        torch.as_tensor(chain.centres, device=device, dtype=torch.float32),
        torch.as_tensor(chain.a, device=device, dtype=torch.float32),
        torch.as_tensor(chain.b, device=device, dtype=torch.float32),
        torch.as_tensor(chain.theta, device=device, dtype=torch.float32),
        torch.as_tensor(blocked, device=device, dtype=torch.float32),
        float(res),
        region_margin_m=cfg.region_margin_m,
        max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m,
        radius_cap_m=None if cfg.region_radius_m is None else float(cfg.region_radius_m),
        refine=cfg.refine,
    )
    path_s = compute_cumulative_arclength(pts_rs)
    orig_regions = regions_from_polytopes(
        polys, seed_points=pts_rs, path_s=path_s, is_bridge=False
    )
    orig_regions += endpoint_regions(
        [pts_rs[0], pts_rs[-1]],
        blocked,
        res,
        region_margin_m=cfg.region_margin_m,
        window_margin_m=cfg.window_margin_m,
        region_radius_m=cfg.region_radius_m,
        id_offset=len(orig_regions),
        path_s=[0.0, float(path_s[-1])],
    )
    t0 = time.perf_counter()
    res_bridge = bridge_disconnected_corridors(
        pts_rs,
        orig_regions,
        blocked=blocked,
        resolution_m=res,
        cfg=cfg,
        device=device,
    )
    bridge_ms = (time.perf_counter() - t0) * 1000.0
    rep = dict(res_bridge.report)
    rep["sample_id"] = sample_id
    rep["bridge_ms"] = round(bridge_ms, 2)
    rep["_blocked"] = blocked
    rep["_res"] = res
    rep["_path"] = pts_rs
    rep["_bridge_result"] = res_bridge
    return rep


def run_maze_dataset(
    data_dir: Path,
    n_samples: int,
    seed: int,
    cfg: BridgeConfig,
    device: str,
    res: float = 0.1,
    up: int = 1,
    station_step_m: float = 1.0,
    station_polygon_scale: Optional[float] = 0.4,
) -> List[Dict[str, object]]:
    adapter = PSEAdapter(resolution_m=res, device=device)
    resolver = MapResolver(data_dir)
    samples = pick_maze_samples(data_dir, n_samples=n_samples, seed=seed)
    rows: List[Dict[str, object]] = []
    t_start = time.perf_counter()
    for idx, (mid, mp, tp) in enumerate(samples):
        k = int(tp.stem.split("_traj_")[1])
        map_used, hits_own, hits_used, status = resolver.resolve(int(mid), k)
        blocked = resolver.blocked(map_used)
        if up > 1:
            blocked = np.repeat(np.repeat(blocked, up, axis=0), up, axis=1)

        traj = np.load(tp).T.astype(np.float64)
        px_col = (traj[:, 0] + 5.0) / 0.1
        px_row = (traj[:, 1] + 5.0) / 0.1
        if up > 1:
            px_col = px_col * up + 0.5 * (up - 1)
            px_row = px_row * up + 0.5 * (up - 1)
        pts_m = np.stack([px_col * res, px_row * res], axis=1)
        if station_polygon_scale is None:          # fixed arc-length baseline
            total_len = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
            n_pts = max(4, min(200, int(round(total_len / station_step_m)) + 1))
            pts_rs = arc_length_resample(pts_m, n_pts)
        else:                                     # plan-5 LiDAR polygon walk
            sel = select_stations(pts_m, blocked, res,
                                  polygon_scale=station_polygon_scale)
            pts_rs = pts_m[sel]

        rep = eval_one(f"maze_{mid}_traj_{k}", blocked, pts_rs, res, adapter, cfg, device)
        rep["pair_status"] = status
        rep["map_used"] = map_used
        rep["wall_hits_own"] = hits_own
        rep["wall_hits_used"] = hits_used
        rep["station_count"] = int(pts_rs.shape[0])
        rows.append(rep)
        if (idx + 1) % 50 == 0 or idx + 1 == len(samples):
            elapsed = time.perf_counter() - t_start
            print(f"[maze_10k] {idx + 1}/{len(samples)} done ({elapsed:.1f}s)", flush=True)
    return rows


def run_sample_data(
    sample_dir: Path,
    cfg: BridgeConfig,
    device: str,
) -> List[Dict[str, object]]:
    files = sorted(sample_dir.glob("*.npz"))
    adapters: Dict[float, PSEAdapter] = {}
    rows: List[Dict[str, object]] = []
    t_start = time.perf_counter()
    for idx, fp in enumerate(files):
        d = np.load(fp, allow_pickle=True)
        meta = json.loads(str(d["meta_json"]))
        res = round(float(meta["r_scene"]), 6)
        if res not in adapters:
            adapters[res] = PSEAdapter(resolution_m=res, device=device)
        blocked = np.asarray(d["occupancy"] > 0.5, dtype=np.uint8)
        pts_rs = np.asarray(d["path_xy"], dtype=np.float64)
        rows.append(eval_one(fp.stem, blocked, pts_rs, res, adapters[res], cfg, device))
        if (idx + 1) % 24 == 0 or idx + 1 == len(files):
            elapsed = time.perf_counter() - t_start
            print(f"[sample_data] {idx + 1}/{len(files)} done ({elapsed:.1f}s)", flush=True)
    return rows


def summarize(tag: str, rows: List[Dict[str, object]]) -> Dict[str, object]:
    n = len(rows)
    n_gaps_before = sum(1 for r in rows if r["gap_count_before"] > 0)
    n_int_gaps_before = sum(1 for r in rows if r["internal_gap_count_before"] > 0)
    n_int_gaps_after = sum(1 for r in rows if r["internal_gap_count_after"] > 0)
    n_gaps_after = sum(1 for r in rows if r["gap_count_after"] > 0)
    n_connected = sum(1 for r in rows if r["start_to_goal_connected"])
    n_ok = sum(1 for r in rows if r["ok"])
    n_orig_coll = sum(1 for r in rows if r["original_collision_count"] > 0)
    n_after_coll = sum(1 for r in rows if r["collision_count"] > 0)
    n_start_cov = sum(1 for r in rows if r["start_covered"])
    n_goal_cov = sum(1 for r in rows if r["goal_covered"])
    n_ep_fail = sum(1 for r in rows if len(r["endpoint_failures"]) > 0)
    n_att_fail = sum(1 for r in rows if len(r["attachment_failures"]) > 0)
    n_ref_fail = sum(1 for r in rows if len(r["refine_failures"]) > 0)

    int_before_cases = [r for r in rows if r["internal_gap_count_before"] > 0]
    n_repaired_internal = sum(1 for r in int_before_cases if r["internal_gap_count_after"] == 0)

    min_areas = [float(r["min_overlap_area"]) for r in rows if float(r["min_overlap_area"]) > 0]
    return {
        "tag": tag,
        "trajectories": n,
        "had_any_gap_before": f"{n_gaps_before}/{n}",
        "had_internal_gap_before": f"{n_int_gaps_before}/{n}",
        "internal_gaps_closed": f"{n_repaired_internal}/{len(int_before_cases)}" if int_before_cases else "0/0",
        "zero_internal_gaps_after": f"{n - n_int_gaps_after}/{n} ({100.0*(n-n_int_gaps_after)/n:.2f}%)",
        "zero_any_gaps_after": f"{n - n_gaps_after}/{n} ({100.0*(n-n_gaps_after)/n:.2f}%)",
        "start_covered": f"{n_start_cov}/{n}",
        "goal_covered": f"{n_goal_cov}/{n}",
        "start_to_goal_connected": f"{n_connected}/{n} ({100.0*n_connected/n:.2f}%)",
        "strict_ok": f"{n_ok}/{n} ({100.0*n_ok/n:.2f}%)",
        "orig_collision_trajs": f"{n_orig_coll}/{n}",
        "total_collision_after_trajs": f"{n_after_coll}/{n}",
        "endpoint_failure_trajs": n_ep_fail,
        "attachment_failure_trajs": n_att_fail,
        "refine_failure_trajs": n_ref_fail,
        "sum_gaps_before": int(sum(r["gap_count_before"] for r in rows)),
        "sum_internal_gaps_before": int(sum(r["internal_gap_count_before"] for r in rows)),
        "sum_bridge_regions_added": int(sum(r["bridge_region_count"] for r in rows)),
        "sum_internal_gaps_after": int(sum(r["internal_gap_count_after"] for r in rows)),
        "sum_gaps_after": int(sum(r["gap_count_after"] for r in rows)),
        "sum_failed_intersections_before": int(sum(r["failed_intersections_before"] for r in rows)),
        "sum_failed_intersections_after": int(sum(r["failed_intersections"] for r in rows)),
        "chain_pair_total": int(sum(r.get("chain_pair_total", 0) for r in rows)),
        "chain_pair_failures": int(sum(r.get("chain_pair_failures", 0) for r in rows)),
        "min_chain_pair_area_m2": round(
            float(min([r["min_chain_pair_area"] for r in rows if r.get("chain_pair_total", 0) > 0] or [0.0])), 6
        ),
        "mean_uncovered_len_before_m": round(float(np.mean([r["uncovered_length_before"] for r in rows])), 4),
        "mean_uncovered_len_after_m": round(float(np.mean([r["uncovered_length_after"] for r in rows])), 4),
        "mean_coverage_ratio_after": round(float(np.mean([r["path_coverage_ratio"] for r in rows])), 5),
        "min_overlap_area_p10_m2": round(float(np.percentile(min_areas, 10)), 4) if min_areas else 0.0,
        "min_overlap_area_min_m2": round(float(min(min_areas)), 4) if min_areas else 0.0,
        "bridge_ms_p50": round(float(np.median([r["bridge_ms"] for r in rows])), 2),
        "bridge_ms_p95": round(float(np.percentile([r["bridge_ms"] for r in rows], 95)), 2),
    }


def _draw_map(ax, blocked: np.ndarray, res: float) -> None:
    h, w = blocked.shape
    extent = [-0.5 * res, (w - 0.5) * res, -0.5 * res, (h - 0.5) * res]
    ax.imshow(blocked, origin="lower", cmap="gray_r", extent=extent, vmin=0, vmax=1, alpha=0.85)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")


def _region_centroid(reg: ConvexRegion) -> np.ndarray:
    if reg.vertices.shape[0] > 0:
        return reg.vertices.mean(axis=0)
    if reg.seed_point is not None:
        return reg.seed_point
    return np.zeros(2, dtype=np.float64)


def render_before_after(row: Dict[str, object], before_path: Path, after_path: Path, title_prefix: str = "") -> None:
    blocked = row["_blocked"]
    res = float(row["_res"])
    path = row["_path"]
    br: BridgeResult = row["_bridge_result"]
    path_s = compute_cumulative_arclength(path)

    xs = path[:, 0]
    ys = path[:, 1]
    pad = 4.0
    h, w = blocked.shape
    xmin = max(-0.5 * res, float(xs.min()) - pad)
    xmax = min((w - 0.5) * res, float(xs.max()) + pad)
    ymin = max(-0.5 * res, float(ys.min()) - pad)
    ymax = min((h - 0.5) * res, float(ys.max()) + pad)

    # --- bridge_before.png ---
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    _draw_map(ax, blocked, res)
    for reg in br.original_regions:
        if reg.vertices.shape[0] >= 3:
            ec = "tab:blue" if reg.collision_free else "crimson"
            fc = "tab:blue" if reg.collision_free else "crimson"
            ax.add_patch(
                MplPolygon(reg.vertices, closed=True, facecolor=fc, edgecolor=ec, alpha=0.16, lw=1.2)
            )
            ax.plot(
                np.append(reg.vertices[:, 0], reg.vertices[0, 0]),
                np.append(reg.vertices[:, 1], reg.vertices[0, 1]),
                color=ec,
                lw=1.0,
                alpha=0.75,
            )
    ax.plot(path[:, 0], path[:, 1], color="#333333", lw=1.5, ls="--", label="Original Path")
    first_gap_lbl = True
    for g in br.gaps_before:
        s_grid = np.linspace(g.gap_start_s, g.gap_end_s, max(4, int(np.ceil(g.gap_length / 0.2)) + 2))
        g_pts = np.vstack([interpolate_path(path, path_s, sv) for sv in s_grid])
        ax.plot(
            g_pts[:, 0],
            g_pts[:, 1],
            color="red",
            lw=3.8,
            solid_capstyle="round",
            label="Uncovered Gap" if first_gap_lbl else None,
        )
        first_gap_lbl = False
    ax.scatter([path[0, 0]], [path[0, 1]], c="lime", edgecolors="black", s=70, zorder=8, label="Start")
    ax.scatter([path[-1, 0]], [path[-1, 1]], c="gold", marker="*", edgecolors="black", s=130, zorder=8, label="Goal")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_title(
        f"{title_prefix}{row['sample_id']} — BEFORE Bridging\n"
        f"orig={row['original_region_count']}, gaps={row['gap_count_before']} "
        f"(internal={row['internal_gap_count_before']}), uncovered={row['uncovered_length_before']:.2f} m, "
        f"failed_intersections={row['failed_intersections_before']}",
        fontsize=10,
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(before_path, dpi=150)
    plt.close(fig)

    # --- bridge_after.png ---
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    _draw_map(ax, blocked, res)
    first_orig = True
    for reg in br.original_regions:
        if reg.vertices.shape[0] >= 3 and reg.collision_free:
            ax.add_patch(
                MplPolygon(
                    reg.vertices,
                    closed=True,
                    facecolor="tab:blue",
                    edgecolor="tab:blue",
                    alpha=0.14,
                    lw=1.1,
                    label="Original Region" if first_orig else None,
                )
            )
            first_orig = False
    bridge_colors = ["limegreen", "darkturquoise", "magenta", "orange", "deepskyblue", "springgreen"]
    first_br = True
    for bi, reg in enumerate(br.bridge_regions):
        if reg.vertices.shape[0] >= 3:
            c = bridge_colors[bi % len(bridge_colors)]
            ax.add_patch(
                MplPolygon(
                    reg.vertices,
                    closed=True,
                    facecolor=c,
                    edgecolor="darkgreen",
                    alpha=0.28,
                    lw=1.6,
                    label="Bridge Region" if first_br else None,
                )
            )
            first_br = False
            if reg.seed_point is not None:
                ax.scatter([reg.seed_point[0]], [reg.seed_point[1]], c="black", marker="x", s=45, zorder=9)
                ax.text(
                    reg.seed_point[0] + 0.15,
                    reg.seed_point[1] + 0.15,
                    f"s={reg.seed_path_s:.1f}",
                    fontsize=6.5,
                    color="black",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.7, lw=0.3),
                    zorder=10,
                )

    # Highlight adjacent intersections along ordered_regions
    first_inter = True
    for i in range(len(br.ordered_regions) - 1):
        r1 = br.ordered_regions[i]
        r2 = br.ordered_regions[i + 1]
        _inter_area, inter_v = convex_intersection_area(r1, r2)
        if inter_v.shape[0] >= 3:
            ax.add_patch(
                MplPolygon(
                    inter_v,
                    closed=True,
                    facecolor="yellow",
                    edgecolor="darkorange",
                    alpha=0.32,
                    lw=1.0,
                    label="Pair Intersection" if first_inter else None,
                )
            )
            first_inter = False

    # Draw overlap graph edges
    by_id = {r.polygon_id: r for r in br.ordered_regions}
    drawn_edges = set()
    first_edge = True
    for u, nbrs in br.overlap_graph.items():
        if u not in by_id:
            continue
        cu = _region_centroid(by_id[u])
        for v, _area in nbrs:
            if v not in by_id:
                continue
            ek = (min(u, v), max(u, v))
            if ek in drawn_edges:
                continue
            drawn_edges.add(ek)
            cv = _region_centroid(by_id[v])
            ax.plot(
                [cu[0], cv[0]],
                [cu[1], cv[1]],
                color="purple",
                lw=0.9,
                alpha=0.65,
                label="Overlap Graph Edge" if first_edge else None,
            )
            first_edge = False

    ax.plot(path[:, 0], path[:, 1], color="black", lw=1.4, label="Path")
    ax.scatter([path[0, 0]], [path[0, 1]], c="lime", edgecolors="black", s=70, zorder=10, label="Start")
    ax.scatter([path[-1, 0]], [path[-1, 1]], c="gold", marker="*", edgecolors="black", s=130, zorder=10, label="Goal")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_title(
        f"{title_prefix}{row['sample_id']} — AFTER Bridging\n"
        f"bridge_added={row['bridge_region_count']}, total={row['total_region_count']}, "
        f"gaps={row['gap_count_after']}, cov={row['path_coverage_ratio']*100:.1f}%, "
        f"connected={row['start_to_goal_connected']}, min_overlap={row['min_overlap_area']:.2f} m^2",
        fontsize=10,
    )
    ax.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(after_path, dpi=150)
    plt.close(fig)


def render_grid_pairs(rows: List[Dict[str, object]], out_path: Path, max_cases: int = 6) -> None:
    chosen = rows[:max_cases]
    if not chosen:
        return
    ncols = 4  # Before / After x 2 cases per row
    nrows = int(np.ceil(len(chosen) / 2))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.0, 3.9 * nrows))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")
    for ci, row in enumerate(chosen):
        r_idx = ci // 2
        c_base = (ci % 2) * 2
        blocked = row["_blocked"]
        res = float(row["_res"])
        path = row["_path"]
        br: BridgeResult = row["_bridge_result"]
        path_s = compute_cumulative_arclength(path)
        pad = 3.5
        h, w = blocked.shape
        xmin = max(-0.5 * res, float(path[:, 0].min()) - pad)
        xmax = min((w - 0.5) * res, float(path[:, 0].max()) + pad)
        ymin = max(-0.5 * res, float(path[:, 1].min()) - pad)
        ymax = min((h - 0.5) * res, float(path[:, 1].max()) + pad)

        ax_b = axes[r_idx, c_base]
        ax_b.axis("on")
        _draw_map(ax_b, blocked, res)
        for reg in br.original_regions:
            if reg.vertices.shape[0] >= 3:
                ec = "tab:blue" if reg.collision_free else "crimson"
                ax_b.add_patch(MplPolygon(reg.vertices, closed=True, facecolor=ec, edgecolor=ec, alpha=0.16, lw=0.9))
        ax_b.plot(path[:, 0], path[:, 1], color="#222", lw=1.0, ls="--")
        for g in br.gaps_before:
            s_grid = np.linspace(g.gap_start_s, g.gap_end_s, max(4, int(np.ceil(g.gap_length / 0.25)) + 2))
            g_pts = np.vstack([interpolate_path(path, path_s, sv) for sv in s_grid])
            ax_b.plot(g_pts[:, 0], g_pts[:, 1], color="red", lw=2.8)
        ax_b.set_xlim(xmin, xmax)
        ax_b.set_ylim(ymin, ymax)
        ax_b.set_xticks([])
        ax_b.set_yticks([])
        ax_b.set_title(
            f"{row['sample_id']} BEFORE\ngaps={row['gap_count_before']}, fail_int={row['failed_intersections_before']}",
            fontsize=8.5,
        )

        ax_a = axes[r_idx, c_base + 1]
        ax_a.axis("on")
        _draw_map(ax_a, blocked, res)
        for reg in br.original_regions:
            if reg.vertices.shape[0] >= 3 and reg.collision_free:
                ax_a.add_patch(MplPolygon(reg.vertices, closed=True, facecolor="tab:blue", edgecolor="tab:blue", alpha=0.14, lw=0.9))
        for reg in br.bridge_regions:
            if reg.vertices.shape[0] >= 3:
                ax_a.add_patch(MplPolygon(reg.vertices, closed=True, facecolor="limegreen", edgecolor="darkgreen", alpha=0.28, lw=1.3))
        ax_a.plot(path[:, 0], path[:, 1], color="black", lw=1.1)
        ax_a.set_xlim(xmin, xmax)
        ax_a.set_ylim(ymin, ymax)
        ax_a.set_xticks([])
        ax_a.set_yticks([])
        ax_a.set_title(
            f"{row['sample_id']} AFTER\n+bridges={row['bridge_region_count']}, conn={row['start_to_goal_connected']}, cov={row['path_coverage_ratio']*100:.0f}%",
            fontsize=8.5,
        )

    fig.suptitle("Disconnected Convex Corridors Repaired by Path-Based Bridging (6 Cases)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def render_summary_chart(maze_rows: List[Dict[str, object]], sample_rows: List[Dict[str, object]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # Panel 1: Before vs After Total Internal Gaps & Failed Intersections
    labels = ["maze_10k (200)", "sample_data (72)"]
    sets = [maze_rows, sample_rows]
    x = np.arange(len(labels))
    w = 0.28
    gaps_b = [sum(r["gap_count_before"] for r in s) for s in sets]
    gaps_a = [sum(r["gap_count_after"] for r in s) for s in sets]
    fail_b = [sum(r["failed_intersections_before"] for r in s) for s in sets]
    fail_a = [sum(r["failed_intersections"] for r in s) for s in sets]

    axes[0].bar(x - w / 2, gaps_b, w, label="Gaps Before", color="salmon", edgecolor="black")
    axes[0].bar(x + w / 2, gaps_a, w, label="Gaps After", color="seagreen", edgecolor="black")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("total gap count")
    axes[0].set_title("Total Path Coverage Gaps (Before vs After)")
    axes[0].legend(fontsize=8)
    for xi, (b, a) in enumerate(zip(gaps_b, gaps_a)):
        axes[0].text(xi - w / 2, b + 1, str(b), ha="center", va="bottom", fontsize=8)
        axes[0].text(xi + w / 2, a + 1, str(a), ha="center", va="bottom", fontsize=8)

    # Panel 2: Adjacent Region Intersection Failures Before vs After
    axes[1].bar(x - w / 2, fail_b, w, label="Failed Pair Overlaps Before", color="indianred", edgecolor="black")
    axes[1].bar(x + w / 2, fail_a, w, label="Failed Pair Overlaps After", color="royalblue", edgecolor="black")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("total broken consecutive links")
    axes[1].set_title("Broken Consecutive Overlaps (Before vs After)")
    axes[1].legend(fontsize=8)
    for xi, (b, a) in enumerate(zip(fail_b, fail_a)):
        axes[1].text(xi - w / 2, b + 1, str(b), ha="center", va="bottom", fontsize=8)
        axes[1].text(xi + w / 2, a + 1, str(a), ha="center", va="bottom", fontsize=8)

    # Panel 3: Start->Goal Connected Rate & Collision-Free Rate After
    conn_r = [100.0 * sum(1 for r in s if r["start_to_goal_connected"]) / len(s) for s in sets]
    zero_int_r = [100.0 * sum(1 for r in s if r["internal_gap_count_after"] == 0) / len(s) for s in sets]
    safe_r = [100.0 * sum(1 for r in s if r["collision_count"] == 0) / len(s) for s in sets]
    w3 = 0.24
    axes[2].bar(x - w3, zero_int_r, w3, label="0 Internal Gaps (%)", color="mediumaquamarine", edgecolor="black")
    axes[2].bar(x, conn_r, w3, label="Start->Goal Connected (%)", color="dodgerblue", edgecolor="black")
    axes[2].bar(x + w3, safe_r, w3, label="100% Collision-Free (%)", color="gold", edgecolor="black")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("percentage (%)")
    axes[2].set_title("Post-Bridging Connectivity & Safety")
    axes[2].legend(fontsize=7.5, loc="lower right")
    for xi, (zi, cn, sf) in enumerate(zip(zero_int_r, conn_r, safe_r)):
        axes[2].text(xi - w3, zi + 1.5, f"{zi:.1f}%", ha="center", va="bottom", fontsize=7.5)
        axes[2].text(xi, cn + 1.5, f"{cn:.1f}%", ha="center", va="bottom", fontsize=7.5)
        axes[2].text(xi + w3, sf + 1.5, f"{sf:.1f}%", ha="center", va="bottom", fontsize=7.5)

    fig.suptitle("Convex Region Bridging Large-Scale Evaluation (n = 200 + 72 Trajectories)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_csv(rows: List[Dict[str, object]], out_path: Path) -> None:
    fields = [k for k in rows[0].keys() if not k.startswith("_")]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fields})


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--maze-dir",
        type=Path,
        default=REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj",
    )
    parser.add_argument(
        "--sample-dir",
        type=Path,
        default=REPO_ROOT / "pathsafe_ellipse-3.0.0" / "ellipsenet" / "assets" / "sample_data" / "trajectories",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "demo" / "bridge_eval")
    parser.add_argument("--n-maze", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bridge-spacing", type=float, default=1.5)
    parser.add_argument("--attach-margin", type=float, default=0.25)
    parser.add_argument("--seed-radius", type=float, default=0.5)
    parser.add_argument("--region-radius", type=float, default=1.0,
                        help="half-extent of the square a region is confined to [m]; "
                             "1.0 means a 2 m x 2 m box")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--station-polygon-scale", type=float, default=0.4,
                        help="plan-5 station walk polygon scale; pass -1 for the "
                             "fixed 1 m arc-length baseline")
    parser.add_argument("--res", type=float, default=0.1, help="maze cell size [m]")
    parser.add_argument("--up", type=int, default=1, help="maze integer upsample factor")
    parser.add_argument("--skip-sample", action="store_true", help="maze_10k only")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = BridgeConfig(
        bridge_spacing=args.bridge_spacing,
        attach_margin=args.attach_margin,
        seed_radius=args.seed_radius,
        region_radius_m=args.region_radius,
    )
    print(f"Device={args.device}, BridgeConfig={cfg}", flush=True)

    scale = None if args.station_polygon_scale is not None and args.station_polygon_scale < 0         else args.station_polygon_scale
    maze_rows = run_maze_dataset(args.maze_dir, args.n_maze, args.seed, cfg, args.device,
                                 res=args.res, up=args.up,
                                 station_polygon_scale=scale)
    sample_rows = [] if args.skip_sample else run_sample_data(args.sample_dir, cfg, args.device)

    summaries = [summarize(f"maze_10k_n{args.n_maze}_res{args.res}", maze_rows)]
    if sample_rows:
        summaries.append(summarize("sample_data_72_movingai", sample_rows))
    for s in summaries:
        print("SUMMARY:", json.dumps(s, ensure_ascii=False), flush=True)

    # Inspect any failures in detail
    for label, rset in [("maze_10k", maze_rows), ("sample_data", sample_rows)][: 2 if sample_rows else 1]:
        bad = [r for r in rset if not r["ok"]]
        print(f"[{label}] not-ok count = {len(bad)}/{len(rset)}", flush=True)
        for r in bad[:10]:
            print(
                f"  NOT_OK {r['sample_id']}: gaps_b={r['gap_count_before']}->a={r['gap_count_after']} "
                f"(int_a={r['internal_gap_count_after']}), start_cov={r['start_covered']}, "
                f"goal_cov={r['goal_covered']}, conn={r['start_to_goal_connected']}, "
                f"ep_fail={r['endpoint_failures']}, att_fail={r['attachment_failures']}, "
                f"ref_fail={r['refine_failures']}, coll_orig={r['original_collision_count']}, "
                f"coll_after={r['collision_count']}, fail_int={r['failed_intersections']}",
                flush=True,
            )

    save_csv(maze_rows, args.out_dir / f"maze_10k_{len(maze_rows)}_bridge.csv")
    if sample_rows:
        save_csv(sample_rows, args.out_dir / "sample_data_72_bridge.csv")
    (args.out_dir / "bridge_summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.no_plot:
        print(f"Saved outputs to {args.out_dir}", flush=True)
        return 0

    # Select best showcase cases (repaired with internal gaps before and fully connected after)
    repaired_maze = [
        r for r in maze_rows
        if r["bridge_region_count"] > 0 and r["start_to_goal_connected"] and r["internal_gap_count_before"] > 0
    ]
    if not repaired_maze:
        repaired_maze = [r for r in maze_rows if r["bridge_region_count"] > 0 and r["start_to_goal_connected"]]
    if not repaired_maze:
        repaired_maze = maze_rows
    repaired_maze_sorted = sorted(
        repaired_maze,
        key=lambda r: (r["internal_gap_count_before"], r["failed_intersections_before"], r["bridge_region_count"]),
        reverse=True,
    )
    render_before_after(
        repaired_maze_sorted[0],
        args.out_dir / "bridge_before.png",
        args.out_dir / "bridge_after.png",
        title_prefix="[maze_10k] ",
    )
    render_grid_pairs(repaired_maze_sorted, args.out_dir / "bridge_grid_6cases.png", max_cases=6)

    if args.no_plot or not sample_rows:
        print(f"Saved outputs to {args.out_dir}", flush=True)
        return 0

    repaired_sd = [
        r for r in sample_rows
        if r["bridge_region_count"] > 0 and r["start_to_goal_connected"]
    ] or sample_rows
    repaired_sd_sorted = sorted(
        repaired_sd,
        key=lambda r: (r["gap_count_before"], r["failed_intersections_before"], r["bridge_region_count"]),
        reverse=True,
    )
    render_before_after(
        repaired_sd_sorted[0],
        args.out_dir / "bridge_before_sample_data.png",
        args.out_dir / "bridge_after_sample_data.png",
        title_prefix="[sample_data] ",
    )

    render_summary_chart(maze_rows, sample_rows, args.out_dir / "bridge_summary.png")
    print(f"Saved outputs to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
