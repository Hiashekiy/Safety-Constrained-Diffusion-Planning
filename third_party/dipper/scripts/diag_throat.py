"""Can a polytope bridge a doorway? Seed inside the throat and inspect."""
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
from ellipsenet.geometry.polytopes import build_polytopes, _vertex_hits, _overlap_mask  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"


def load_sample(mid: str):
    occ = DATA_DIR / f"maze_occu_{mid}.png"
    trajs = sorted(DATA_DIR.glob(f"maze_{mid}_traj_*.npy"))
    blocked = (np.asarray(Image.open(occ)) >= 50).astype(np.uint8)
    blocked = np.repeat(np.repeat(blocked, 2, axis=0), 2, axis=1)
    traj = np.load(trajs[0]).T.astype(np.float64)
    px_col = (traj[:, 0] + 5.0) / 0.1 * 2 + 0.5
    px_row = (traj[:, 1] + 5.0) / 0.1 * 2 + 0.5
    pts_m = np.stack([px_col * 0.25, px_row * 0.25], axis=1)
    total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
    n = max(4, min(200, int(round(total / 1.0)) + 1))
    return blocked, arc_length_resample(pts_m, n)


def build_pt(seed_pt, blocked, cfg, r=0.5, theta=0.0, margin=0.02):
    c = torch.as_tensor(np.asarray([seed_pt]), dtype=torch.float32)
    p = build_polytopes(c, torch.as_tensor([r]), torch.as_tensor([r]),
                        torch.as_tensor([theta]),
                        torch.as_tensor(blocked, dtype=torch.float32), 0.25,
                        region_margin_m=margin, max_planes=cfg.max_planes,
                        window_margin_m=cfg.window_margin_m, refine=True)
    return p


def main(mid: str) -> None:
    blocked, pts_rs = load_sample(mid)
    cfg = B.BridgeConfig()
    path_s = B.compute_cumulative_arclength(pts_rs)
    adapter = PSEAdapter(resolution_m=0.25, device="cpu")
    chain = adapter.infer(blocked, pts_rs)
    polys = build_polytopes(
        torch.as_tensor(chain.centres, dtype=torch.float32),
        torch.as_tensor(chain.a, dtype=torch.float32),
        torch.as_tensor(chain.b, dtype=torch.float32),
        torch.as_tensor(chain.theta, dtype=torch.float32),
        torch.as_tensor(blocked, dtype=torch.float32), 0.25,
        region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m, refine=cfg.refine)
    orig = B.regions_from_polytopes(polys, seed_points=pts_rs, path_s=path_s, is_bridge=False)
    # fill coverage so we can compare
    for r in orig:
        r.covered_intervals = B.clip_polyline_by_halfspaces(pts_rs, path_s, r.A, r.b, eps=1e-7)

    left = [r for r in orig if r.polygon_id == 18][0]
    right = [r for r in orig if r.polygon_id == 29][0]
    print("left(18) ivs:", [(round(a, 3), round(b, 3)) for a, b in left.covered_intervals], "area", round(left.area, 2))
    print("right(29) ivs:", [(round(a, 3), round(b, 3)) for a, b in right.covered_intervals], "area", round(right.area, 2))

    lo, hi = float(sys.argv[2]) if len(sys.argv) > 2 else 23.696, float(sys.argv[3]) if len(sys.argv) > 3 else 24.223
    print("--- path geometry across the gap ---")
    for s in np.linspace(lo - 0.6, hi + 0.6, 13):
        p = B.interpolate_path(pts_rs, path_s, s)
        print(f"  s={s:.3f} pt=({p[0]:.3f},{p[1]:.3f})")

    print("--- seeds inside the throat ---")
    for s in list(np.linspace(lo, hi, 6)) + [lo - 0.25, hi + 0.25]:
        pt = B.interpolate_path(pts_rs, path_s, s)
        p = build_pt(pt, blocked, cfg)
        A, b, conv, feas, cok = p.A[0], p.b[0], bool(p.converged[0]), bool(p.feasible[0]), bool(p.centre_ok[0])
        regs = B.regions_from_polytopes(p, seed_points=np.asarray([pt]), path_s=np.asarray([s]), is_bridge=True)
        reg = regs[0]
        cf = B.exact_region_collision_free(reg, blocked, 0.25)
        slack = float((reg.b - reg.A @ pt).min())
        inter_l, _ = B.convex_intersection_area(reg, left)
        inter_r, _ = B.convex_intersection_area(reg, right)
        print(f"  s={s:.3f} pt=({pt[0]:.2f},{pt[1]:.2f}) planes={reg.A.shape[0]} conv={conv} feas={feas} cok={cok} "
              f"slack={slack:+.4f} cf={cf} area={reg.area:.2f} ivs={[(round(x,3), round(y,3)) for x,y in reg.covered_intervals]} "
              f"interL={inter_l:.3f} interR={inter_r:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "4813")
