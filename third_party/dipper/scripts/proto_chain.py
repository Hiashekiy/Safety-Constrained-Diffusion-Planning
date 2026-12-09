"""Prototype: build a bridge chain whose consecutive regions overlap by construction."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import ellipsenet.geometry.bridge as B  # noqa: E402
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.25


def load(mid: str):
    blocked = (np.asarray(Image.open(DATA_DIR / f"maze_occu_{mid}.png")) >= 50).astype(np.uint8)
    blocked = np.repeat(np.repeat(blocked, 2, axis=0), 2, axis=1)
    traj = np.load(sorted(DATA_DIR.glob(f"maze_{mid}_traj_*.npy"))[0]).T.astype(np.float64)
    pc = (traj[:, 0] + 5.0) / 0.1 * 2 + 0.5
    pr = (traj[:, 1] + 5.0) / 0.1 * 2 + 0.5
    pts_m = np.stack([pc * RES, pr * RES], axis=1)
    total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
    n = max(4, min(200, int(round(total / 1.0)) + 1))
    return blocked, arc_length_resample(pts_m, n)


def slack_at(reg, pt):
    return float((reg.b - reg.A @ pt).min())


def forward_reach(reg, pts, path_s, s_cur):
    ivs = B.clip_polyline_by_halfspaces(pts, path_s, reg.A, reg.b, eps=1e-7)
    reach = None
    for a, b in ivs:
        if a - 1e-6 <= s_cur <= b + 1e-6:
            reach = max(reach if reach is not None else -1e9, b)
    return reach, ivs


def main(mid: str, gap_index: int = 0) -> None:
    blocked, pts = load(mid)
    cfg = B.BridgeConfig()
    path_s = B.compute_cumulative_arclength(pts)
    adapter = PSEAdapter(resolution_m=RES, device="cpu")
    chain = adapter.infer(blocked, pts)
    polys = build_polytopes(
        torch.as_tensor(chain.centres, dtype=torch.float32),
        torch.as_tensor(chain.a, dtype=torch.float32),
        torch.as_tensor(chain.b, dtype=torch.float32),
        torch.as_tensor(chain.theta, dtype=torch.float32),
        torch.as_tensor(blocked, dtype=torch.float32), RES,
        region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m, refine=cfg.refine)
    orig = B.regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
    res = B.bridge_disconnected_corridors(pts, orig, blocked=blocked, resolution_m=RES, cfg=cfg, device="cpu")
    rmap = {r.polygon_id: r for r in orig}
    gaps = res.gaps_before
    print(f"gaps={len(gaps)} uncovered_before={res.report['uncovered_length_before']:.3f}")
    if not gaps:
        return
    g = gaps[gap_index]
    print(f"gap {g.gap_id} {g.kind} ({g.gap_start_s:.3f},{g.gap_end_s:.3f}) L={g.left_polygon_ids} R={g.right_polygon_ids}")

    L = rmap[g.left_polygon_ids[0]]
    R = rmap[g.right_polygon_ids[0]]
    s_g0, s_g1 = g.gap_start_s, g.gap_end_s
    inset = 1e-3
    margin = cfg.attach_margin

    # pick the deepest seed that is still strictly inside L before the gap
    s_cur = max(0.0, s_g0 - margin)
    for _ in range(40):
        pt = B.interpolate_path(pts, path_s, s_cur)
        if slack_at(L, pt) > inset:
            break
        s_cur = max(0.0, s_cur - 0.02)
    print(f"start seed s={s_cur:.3f} slack_in_L={slack_at(L, B.interpolate_path(pts, path_s, s_cur)):+.4f}")

    cursor = 0
    for it in range(40):
        pt = B.interpolate_path(pts, path_s, s_cur)
        regs = B.existing_ellipse_corridor_builder(np.asarray([pt]), [s_cur], blocked, RES, cfg, 1000 + it, "cpu")
        if not regs:
            print(f"  iter{it} s={s_cur:.3f}: no region produced"); break
        reg = regs[0]
        sl = slack_at(reg, pt)
        ok = reg.collision_free and sl > inset
        reach, ivs = forward_reach(reg, pts, path_s, s_cur)
        inter_L, _ = B.convex_intersection_area(reg, L)
        print(f"  iter{it} s={s_cur:.3f} area={reg.area:.2f} cf={reg.collision_free} slack={sl:+.4f} "
              f"reach={reach if reach is None else round(reach,3)} ivs={[(round(a,3),round(b,3)) for a,b in ivs]} "
              f"interL={inter_L:.3f}")
        if not ok:
            print("  -> stop: seed not admissible")
            break
        if reach is not None and reach >= s_g1 + margin:
            inter_R, _ = B.convex_intersection_area(reg, R)
            print(f"  -> reached beyond right coverage: interR={inter_R:.3f} (slack_R={slack_at(R, B.interpolate_path(pts, path_s, min(reach, s_g1 + margin))):+.4f})")
            break
        if reach is None:
            print("  -> stop: region does not cover its own seed")
            break
        nxt = min(reach - inset, s_cur + cfg.bridge_spacing)
        if nxt <= s_cur + 0.01:
            print(f"  -> stop: no progress (reach={reach:.3f})")
            break
        L = reg
        s_cur = nxt


if __name__ == "__main__":
    a = sys.argv
    main(a[1] if len(a) > 1 else "369", int(a[2]) if len(a) > 2 else 0)