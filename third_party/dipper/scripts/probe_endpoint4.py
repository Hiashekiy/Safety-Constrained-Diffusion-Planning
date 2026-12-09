import sys, os, numpy as np, torch
ROOT = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon"
for p in (ROOT + r"\pathsafe_ellipse-3.0.0", ROOT + r"\dipper\scripts", ROOT + r"\src"):
    sys.path.insert(0, p)
from eval_bridge_large import eval_one
from traj_map import MapResolver
from maze_pilot.pse_adapter import PSEAdapter
from maze_pilot.stations import select_stations
from ellipsenet.geometry.bridge import BridgeConfig
DATA = ROOT + r"\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj"
res = 0.1
resolver = MapResolver(DATA); adapter = PSEAdapter(resolution_m=res)
cfg = BridgeConfig(region_radius_m=1.0)
for sid in ["maze_3310_traj_6", "maze_742_traj_43", "maze_8873_traj_50", "maze_7384_traj_73", "maze_4047_traj_93"]:
    mid = int(sid.split("_")[1]); k = int(sid.split("_traj_")[1])
    pts = np.load(os.path.join(DATA, f"maze_{mid}_traj_{k}.npy")).T.astype(np.float64)
    map_used, _, _, status = resolver.resolve(mid, k)
    blocked = resolver.blocked(map_used)
    pts_m = np.stack([(pts[:, 0] + 5.0) / 0.1 * res, (pts[:, 1] + 5.0) / 0.1 * res], axis=1)
    st = pts_m[select_stations(pts_m, blocked, res, polygon_scale=0.4)]
    rep = eval_one(sid, blocked, st, res, adapter, cfg, "cpu")
    print(sid, "start", rep["start_covered"], "goal", rep["goal_covered"],
          "conn", rep["start_to_goal_connected"], "gaps_before", rep["gap_count_before"],
          "gaps_after", rep["gap_count_after"], "ep", rep["endpoint_failures"],
          "regions", rep["original_region_count"], "collisions", rep["collision_count"])
