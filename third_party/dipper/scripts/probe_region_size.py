import sys
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import eval_bridge_large as E
import numpy as np
from maze_pilot.pse_adapter import PSEAdapter
from ellipsenet.geometry.bridge import BridgeConfig, _attach_coverage, compute_cumulative_arclength, regions_from_polytopes
from ellipsenet.geometry.polytopes import build_polytopes
import torch
from traj_map import MapResolver

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1
res = MapResolver(DATA)
ad = PSEAdapter(resolution_m=RES, device="cpu")
cfg = BridgeConfig(region_radius_m=2.0)

for mid in (0, 4813):
    used, *_ = res.resolve(mid, 0)
    blocked = res.blocked(used)
    t = res.traj(mid, 0)
    pts = np.stack([t[:, 0] + 5.0, t[:, 1] + 5.0], axis=1)
    ch = ad.infer(blocked, pts)
    polys = build_polytopes(
        torch.as_tensor(ch.centres, dtype=torch.float32), torch.as_tensor(ch.a, dtype=torch.float32),
        torch.as_tensor(ch.b, dtype=torch.float32), torch.as_tensor(ch.theta, dtype=torch.float32),
        torch.as_tensor(blocked, dtype=torch.float32), RES,
        region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m, radius_cap_m=cfg.region_radius_m, refine=cfg.refine)
    path_s = compute_cumulative_arclength(pts)
    regs = regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
    _, merged, gaps = _attach_coverage(regs, pts, path_s, cfg)
    areas = np.array([abs(np.dot(r.vertices[:,0], np.roll(r.vertices[:,1], -1)) - np.dot(r.vertices[:,1], np.roll(r.vertices[:,0], -1)))*0.5 for r in regs if r.vertices.shape[0] >= 3])
    half = np.array([max(np.abs(r.vertices[:,0]-ch.centres[i,0]).max(), np.abs(r.vertices[:,1]-ch.centres[i,1]).max()) for i, r in enumerate(regs) if r.vertices.shape[0] >= 3])
    cov = 1 - sum(g.gap_length for g in gaps) / float(path_s[-1])
    print(f"maze_{mid} map {used}: N={len(ch.a)} a_med={np.median(ch.a):.2f} a_max={ch.a.max():.2f} b_med={np.median(ch.b):.2f}")
    print(f"  regions={len(regs)} used={len(areas)} coverage={cov*100:.2f}% gaps={len(gaps)}")
    print(f"  area [m2]: median {np.median(areas):.2f}  max {areas.max():.2f}   (cap circle area {np.pi*1.98**2:.1f})")
    print(f"  half-extent [m]: median {np.median(half):.2f}  max {half.max():.2f}   (cap 1.98)")
    print(f"  collision_free=False: {sum(1 for r in regs if not getattr(r,'collision_free',True))}")
