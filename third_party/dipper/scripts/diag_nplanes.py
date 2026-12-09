import sys
import numpy as np
import torch
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import viz_regions_native as V
from ellipsenet.geometry.bridge import BridgeConfig, regions_from_polytopes, compute_cumulative_arclength
from ellipsenet.geometry.polytopes import build_polytopes

cfg = BridgeConfig()
print("cfg.max_planes =", cfg.max_planes)
for mid in ["0", "4813"]:
    b, p = V.load(mid)
    ch = V.PSEAdapter(resolution_m=V.RES, device="cpu").infer(b, p)
    t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt)
    polys = build_polytopes(t(ch.centres), t(ch.a), t(ch.b), t(ch.theta), t(b), V.RES,
                            region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
                            window_margin_m=cfg.window_margin_m, refine=cfg.refine)
    npl = polys.n_planes.cpu().numpy()
    print(f"maze_{mid}: N={len(npl)} n_planes min/med/max = {npl.min()}/{int(np.median(npl))}/{npl.max()}")
    hist = {int(k): int((npl == k).sum()) for k in np.unique(npl)}
    print("   histogram:", hist)
    H, W = b.shape
    rc = np.stack([np.round(ch.centres[:, 1] / V.RES).astype(int).clip(0, H - 1),
                   np.round(ch.centres[:, 0] / V.RES).astype(int).clip(0, W - 1)], axis=1)
    blk_c = b[rc[:, 0], rc[:, 1]] > 0.5
    print(f"   centres in blocked cell: {int(blk_c.sum())}")
    path_s = compute_cumulative_arclength(p)
    regs = regions_from_polytopes(polys, seed_points=p, path_s=path_s, is_bridge=False)
    bad = [(r.polygon_id, int(npl[r.polygon_id]), bool(blk_c[r.polygon_id]),
            bool(polys.converged[r.polygon_id].item()), bool(polys.feasible[r.polygon_id].item()),
            bool(polys.centre_ok[r.polygon_id].item()))
           for r in regs if not getattr(r, "collision_free", True)]
    print(f"   collision_free False: {len(bad)}")
    for row in bad[:20]:
        print("      poly_id=%d n_planes=%d centre_blocked=%s converged=%s feasible=%s centre_ok=%s" % row)
