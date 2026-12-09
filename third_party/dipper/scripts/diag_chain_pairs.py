"""Replicate one gap's chain and print every consecutive overlap area."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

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
    region_slack,
    regions_from_polytopes,
)
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402


def load(mp: Path, tp: Path, res: float = 0.25, up: int = 2):
    im = E.read_occupancy(mp)
    blocked = (im >= 50).astype(np.uint8)
    blocked = np.repeat(np.repeat(blocked, up, axis=0), up, axis=1)
    traj = np.load(tp).T.astype(np.float64)
    px_col = (traj[:, 0] + 5.0) / 0.1
    px_row = (traj[:, 1] + 5.0) / 0.1
    px_col = px_col * up + 0.5 * (up - 1)
    px_row = px_row * up + 0.5 * (up - 1)
    pts_m = np.stack([px_col * res, px_row * res], axis=1)
    total_len = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
    n_pts = max(4, min(200, int(round(total_len / 1.0)) + 1))
    return blocked, arc_length_resample(pts_m, n_pts)


def evaluate(mid: str) -> int:
    data_dir = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
    cfg = BridgeConfig()
    res = 0.25
    adapter = PSEAdapter(resolution_m=res, device="cpu")
    sample = next(s for s in E.pick_maze_samples(data_dir, n_samples=200, seed=42) if s[0] == mid)
    _, mp, tp = sample
    blocked, pts = load(mp, tp)
    path_s = compute_cumulative_arclength(pts)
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
    originals = regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
    for reg in originals:
        reg.collision_free = exact_region_collision_free(reg, blocked, res)
    region_map = {r.polygon_id: r for r in originals}
    _, merged_before, gaps_before = _attach_coverage(originals, pts, path_s, cfg)
    next_id = [max((r.polygon_id for r in originals), default=-1) + 1]
    print(f"maze_{mid}: gaps={len(gaps_before)} regions={len(originals)} cf={sum(r.collision_free for r in originals)}")
    for gap in gaps_before:
        if gap.is_endpoint_gap or not gap.left_polygon_ids or not gap.right_polygon_ids:
            print(f" gap {gap.gap_id} {gap.kind} at [{gap.gap_start_s:.3f},{gap.gap_end_s:.3f}] -> endpoint")
            continue
        left_block = max((m for m in merged_before if m.end_s <= gap.gap_start_s + 1e-4), key=lambda m: m.end_s)
        right_block = min((m for m in merged_before if m.start_s >= gap.gap_end_s - 1e-4), key=lambda m: m.start_s)
        left_reg, s_att_l, s_anchor_l = _select_attachment_seed(region_map, gap.left_polygon_ids, left_block, gap.gap_start_s, "left", pts, path_s, cfg)
        right_reg, s_att_r, s_anchor_r = _select_attachment_seed(region_map, gap.right_polygon_ids, right_block, gap.gap_end_s, "right", pts, path_s, cfg)
        if left_reg is None or right_reg is None:
            print(f" gap {gap.gap_id} [{gap.gap_start_s:.3f},{gap.gap_end_s:.3f}] no attachment")
            continue
        s_anchor_in = _deepest_interior_s(left_reg, pts, path_s, s_anchor_l, gap.gap_start_s, 1e-4)
        target_s = _first_interior_s(right_reg, pts, path_s, gap.gap_end_s, s_anchor_r, 1e-4)
        chain_regs, chain_s, chain_fail = _build_overlapping_chain(
            left_reg, s_anchor_in, target_s, pts, path_s, blocked, res, cfg, next_id,
            stop_region=right_reg, device="cpu",
        )
        print(f" gap {gap.gap_id} [{gap.gap_start_s:.3f},{gap.gap_end_s:.3f}] len={gap.gap_length:.3f} "
              f"anchor_s={s_anchor_in:.3f} target_s={target_s:.3f} steps={len(chain_regs)} fails={chain_fail}")
        seq = [("left", left_reg, s_anchor_in)] + [("br", r, s) for r, s in zip(chain_regs, chain_s)] + [("right", right_reg, target_s)]
        for i in range(len(seq) - 1):
            (ka, ra, sa), (kb, rb, sb) = seq[i], seq[i + 1]
            area, _ = convex_intersection_area(ra, rb)
            print(f"    pair {i}: {ka}#{ra.polygon_id}(s={sa:.3f}) - {kb}#{rb.polygon_id}(s={sb:.3f}) area={area:.6f}")
        print(f"    last region covers target: {region_slack(chain_regs[-1], interpolate_path(pts, path_s, target_s)) if chain_regs else float('nan'):+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(evaluate(sys.argv[1] if len(sys.argv) > 1 else "4813"))
