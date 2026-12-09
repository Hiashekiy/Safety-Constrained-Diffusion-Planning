"""Print why the overlapping-chain builder fails on maze samples with internal gaps."""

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
    _first_interior_s,
    _build_overlapping_chain,
    convex_intersection_area,
    existing_ellipse_corridor_builder,
    region_slack,
    _attach_coverage,
    compute_cumulative_arclength,
    interpolate_path,
)
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402

TARGETS = {"4813", "7516", "9776", "3372", "365", "5399", "2214"}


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


def main() -> int:
    data_dir = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
    cfg = BridgeConfig()
    res = 0.25
    adapter = PSEAdapter(resolution_m=res, device="cpu")
    samples = [s for s in E.pick_maze_samples(data_dir, n_samples=200, seed=42) if s[0] in TARGETS]
    print(f"samples={len(samples)}")

    for mid, mp, tp in samples:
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
        from ellipsenet.geometry.bridge import regions_from_polytopes
        originals = regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
        for reg in originals:
            reg.collision_free = True
        _, merged_before, gaps_before = _attach_coverage(originals, pts, path_s, cfg)
        internal = [g for g in gaps_before if not g.is_endpoint_gap]
        rep = E.eval_one(f"maze_{mid}", blocked, pts, res, adapter, cfg, "cpu")
        br = rep["_bridge_result"]
        print(f"\n#### maze_{mid}: gaps_before={len(gaps_before)} internal={len(internal)} "
              f"bridges={br.report['bridge_region_count']} internal_after={br.report['internal_gap_count_after']}")
        print(f"     gap_failures={br.report['gap_failures']}")
        print(f"     attachment_failures={br.report['attachment_failures']}")
        region_map = {r.polygon_id: r for r in originals}
        for g in internal:
            cand = [region_map.get(pid) for pid in g.left_polygon_ids]
            cand = [c for c in cand if c is not None]
            if not cand:
                print(f"  gap {g.gap_id} [{g.gap_start_s:.3f},{g.gap_end_s:.3f}] len={g.gap_length:.3f} no left region")
                continue
            left = cand[0]
            p_start = interpolate_path(pts, path_s, g.gap_start_s)
            s_in = _first_interior_s(left, pts, path_s, g.gap_start_s, max(0.0, g.gap_start_s - 1.0), 1e-4)
            pt = interpolate_path(pts, path_s, s_in) if s_in is not None else p_start
            built = existing_ellipse_corridor_builder(pt[None], [s_in or g.gap_start_s], blocked, res, cfg, id_offset=5000, device="cpu")
            own_slack = region_slack(built[0], pt) if built else float("nan")
            area = built[0].area if built else 0.0
            cf = built[0].collision_free if built else False
            print(f"  gap {g.gap_id} [{g.gap_start_s:.3f},{g.gap_end_s:.3f}] len={g.gap_length:.3f} "
                  f"slack_at_boundary={region_slack(left, p_start):+.4f} s_in={s_in} "
                  f"built: area={area:.2f} cf={cf} own_slack={own_slack:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
