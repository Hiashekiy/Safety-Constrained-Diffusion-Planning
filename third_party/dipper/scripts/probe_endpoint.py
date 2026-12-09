import sys, os, numpy as np, torch
ROOT = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon"
sys.path.insert(0, ROOT + r"\pathsafe_ellipse-3.0.0")
sys.path.insert(0, ROOT + r"\dipper\scripts")
sys.path.insert(0, ROOT + r"\src")
from traj_map import MapResolver
from maze_pilot.pse_adapter import PSEAdapter
from maze_pilot.stations import select_stations
from ellipsenet.geometry.polytopes import build_polytopes
from ellipsenet.geometry.bridge import (BridgeConfig, compute_cumulative_arclength,
                                        _attach_coverage, regions_from_polytopes)

DATA = ROOT + r"\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj"
res = 0.1
resolver = MapResolver(DATA)
adapter = PSEAdapter(resolution_m=res)
cfg = BridgeConfig(region_radius_m=1.0)

def run(mid, k, use_cap):
    pts = np.load(os.path.join(DATA, f"maze_{mid}_traj_{k}.npy")).T.astype(np.float64)
    map_used, h_own, h_used, status = resolver.resolve(int(mid), k)
    blocked = resolver.blocked(map_used)
    pts_m = np.stack([(pts[:, 0] + 5.0) / 0.1 * res, (pts[:, 1] + 5.0) / 0.1 * res], axis=1)
    sel = select_stations(pts_m, blocked, res, polygon_scale=0.4)
    st = pts_m[sel]
    ch = adapter.infer(blocked, st)
    t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))
    polys = build_polytopes(t(ch.centres), t(ch.a), t(ch.b), t(ch.theta), t(blocked), float(res),
                            region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
                            window_margin_m=cfg.window_margin_m,
                            radius_cap_m=cfg.region_radius_m if use_cap else None,
                            refine=cfg.refine)
    path_s = compute_cumulative_arclength(st)
    regs = regions_from_polytopes(polys, seed_points=st, path_s=path_s, is_bridge=False)
    intervals, merged, gaps = _attach_coverage(regs, st, path_s, cfg)
    from ellipsenet.geometry.bridge import exact_region_collision_free
    cf = [exact_region_collision_free(r, blocked, res) for r in regs[:3]]
    start_inside = [bool(np.all(r.A @ st[0] <= r.b + 1e-6)) for r in regs[:3]]
    print(f"maze_{mid} k={k} cap={use_cap} stations={len(st)} regions={len(regs)} "
          f"cf[:3]={cf} start_inside[:3]={start_inside} gaps={len(gaps)}")
    print("   station0", np.round(st[0],3), "centre0", np.round(ch.centres[0],3))

for mid in ["7384", "8873", "4047"]:
    run(mid, 0, False)
    run(mid, 0, True)
