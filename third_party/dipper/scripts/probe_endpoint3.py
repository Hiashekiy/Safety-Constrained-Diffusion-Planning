import csv, sys, os, numpy as np, torch
ROOT = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon"
for p in (ROOT + r"\pathsafe_ellipse-3.0.0", ROOT + r"\dipper\scripts", ROOT + r"\src"):
    sys.path.insert(0, p)
from traj_map import MapResolver
from maze_pilot.pse_adapter import PSEAdapter
from maze_pilot.stations import select_stations
from ellipsenet.geometry.polytopes import build_polytopes
from ellipsenet.geometry.bridge import BridgeConfig
DATA = ROOT + r"\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj"
res = 0.1; cfg = BridgeConfig(region_radius_m=1.0)
resolver = MapResolver(DATA); adapter = PSEAdapter(resolution_m=res)
t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))
for sid, where in [("maze_3310_traj_6","start"), ("maze_742_traj_43","start"), ("maze_8873_traj_50","start")]:
    mid = int(sid.split("_")[1]); k = int(sid.split("_traj_")[1])
    pts = np.load(os.path.join(DATA, f"maze_{mid}_traj_{k}.npy")).T.astype(np.float64)
    map_used, _, _, _ = resolver.resolve(mid, k)
    blocked = resolver.blocked(map_used)
    pts_m = np.stack([(pts[:, 0] + 5.0) / 0.1 * res, (pts[:, 1] + 5.0) / 0.1 * res], axis=1)
    st = pts_m[select_stations(pts_m, blocked, res, polygon_scale=0.4)]
    ch = adapter.infer(blocked, st)
    polys = build_polytopes(t(ch.centres), t(ch.a), t(ch.b), t(ch.theta), t(blocked), float(res),
        region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m, radius_cap_m=1.0, refine=cfg.refine)
    A = polys.A[0].detach().numpy(); b = polys.b[0].detach().numpy()
    p0 = st[0]; c0 = ch.centres[0]
    slack = A @ p0 - b
    viol = [(int(i), round(float(slack[i]),3)) for i in range(A.shape[0]) if slack[i] > 1e-9]
    print(f"{sid}: delta=", np.round(p0 - c0,3), "|d|=", round(float(np.linalg.norm(p0-c0)),3),
          "n_planes", A.shape[0])
    for i,v in viol[:6]:
        print("   plane", i, np.round(A[i],3), "off", round(float(b[i]),3), "slack", v,
              "WINDOW" if 4 <= i < 8 else ("MAP" if i < 4 else "OBS"))
