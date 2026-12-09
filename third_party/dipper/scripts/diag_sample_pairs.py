"""Trace chain construction on sample_data npz cases."""

from __future__ import annotations

import json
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
    _gap_hits_blocked,
    _select_attachment_seed,
    compute_cumulative_arclength,
    convex_intersection_area,
    exact_region_collision_free,
    interpolate_path,
    region_slack,
    regions_from_polytopes,
)
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402


def trace(fp: Path, max_gaps: int = 2) -> None:
    d = np.load(fp, allow_pickle=True)
    blocked = np.asarray(d["occupancy"] > 0.5, dtype=np.uint8)
    pts = np.asarray(d["path_xy"], dtype=np.float64)
    res = float(round(float(json.loads(str(d["meta_json"]))["r_scene"]), 6))
    cfg = BridgeConfig()
    adapter = PSEAdapter(resolution_m=res, device="cpu")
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
    print(f"\n{fp.stem}: res={res} regions={len(originals)} cf={sum(r.collision_free for r in originals)} "
          f"len={path_s[-1]:.2f} gaps={len(gaps_before)}")
    shown = 0
    for gap in gaps_before:
        if shown >= max_gaps:
            break
        if gap.is_endpoint_gap or not gap.left_polygon_ids or not gap.right_polygon_ids:
            print(f" gap {gap.gap_id} {gap.kind} [{gap.gap_start_s:.3f},{gap.gap_end_s:.3f}] endpoint")
            continue
        hit, frac = _gap_hits_blocked(gap, pts, path_s, blocked, res)
        left_block = max((m for m in merged_before if m.end_s <= gap.gap_start_s + 1e-4), key=lambda m: m.end_s)
        right_block = min((m for m in merged_before if m.start_s >= gap.gap_end_s - 1e-4), key=lambda m: m.start_s)
        left_reg, s_att_l, s_anchor_l = _select_attachment_seed(region_map, gap.left_polygon_ids, left_block, gap.gap_start_s, "left", pts, path_s, cfg)
        right_reg, s_att_r, s_anchor_r = _select_attachment_seed(region_map, gap.right_polygon_ids, right_block, gap.gap_end_s, "right", pts, path_s, cfg)
        if left_reg is None or right_reg is None:
            print(f" gap {gap.gap_id} [{gap.gap_start_s:.3f},{gap.gap_end_s:.3f}] no attachment "
                  f"(left={left_reg is not None}, right={right_reg is not None})")
            continue
        s_anchor_in = _deepest_interior_s(left_reg, pts, path_s, s_anchor_l, gap.gap_start_s, 1e-4)
        target_s = _first_interior_s(right_reg, pts, path_s, gap.gap_end_s, s_anchor_r, 1e-4)
        chain_regs, chain_s, chain_fail = _build_overlapping_chain(
            left_reg, s_anchor_in, target_s, pts, path_s, blocked, res, cfg, next_id,
            stop_region=right_reg, device="cpu",
        )
        print(f" gap {gap.gap_id} [{gap.gap_start_s:.3f},{gap.gap_end_s:.3f}] len={gap.gap_length:.3f} "
              f"blocked={hit}({frac:.2f}) anchor={s_anchor_in:.3f} target={target_s:.3f} "
              f"steps={len(chain_regs)} fails={chain_fail}")
        seq = [("left", left_reg, s_anchor_in)] + [("br", r, s) for r, s in zip(chain_regs, chain_s)] + [("right", right_reg, target_s)]
        for i in range(len(seq) - 1):
            (ka, ra, sa), (kb, rb, sb) = seq[i], seq[i + 1]
            area, _ = convex_intersection_area(ra, rb)
            flag = "" if area > cfg.intersection_area_eps else "  <-- NO OVERLAP"
            print(f"    {ka}#{ra.polygon_id}(s={sa:.3f}) - {kb}#{rb.polygon_id}(s={sb:.3f}) area={area:.6f}{flag}")
        shown += 1


def main() -> int:
    sample_dir = E.REPO_ROOT / "pathsafe_ellipse-3.0.0" / "ellipsenet" / "assets" / "sample_data" / "trajectories"
    files = sorted(sample_dir.glob("*.npz"))[:12]
    for fp in files:
        trace(fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
