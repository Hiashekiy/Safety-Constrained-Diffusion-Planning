import csv, sys, os, numpy as np, torch, ast
ROOT = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon"
sys.path.insert(0, ROOT + r"\pathsafe_ellipse-3.0.0")
sys.path.insert(0, ROOT + r"\dipper\scripts")
sys.path.insert(0, ROOT + r"\src")
from traj_map import MapResolver
from maze_pilot.pse_adapter import PSEAdapter
from maze_pilot.stations import select_stations
from ellipsenet.geometry.polytopes import build_polytopes
from ellipsenet.geometry.bridge import (BridgeConfig, compute_cumulative_arclength,
    _attach_coverage, regions_from_polytopes, exact_region_collision_free,
    bridge_disconnected_corridors)
DATA = ROOT + r"\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj"
rows = list(csv.DictReader(open(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts\demo\bridge_eval_1000_cap\maze_10k_1000_bridge.csv", newline="")))
fails = [r for r in rows if r["endpoint_failures"].strip() not in ("[]", "")]
print("endpoint-failing rows:", len(fails))
kinds = {}
for r in fails:
    for d in ast.literal_eval(r["endpoint_failures"]):
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
print("kinds:", kinds)
lens = [d["length"] for r in fails for d in ast.literal_eval(r["endpoint_failures"])]
lens.sort()
print("gap length m: n=%d p50=%.3f p90=%.3f max=%.3f" % (len(lens), lens[len(lens)//2], lens[int(0.9*len(lens))], lens[-1]))
res = 0.1
resolver = MapResolver(DATA)
adapter = PSEAdapter(resolution_m=res)
cfg = BridgeConfig(region_radius_m=1.0)
t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))
for r in fails[:6]:
    sid = r["sample_id"]
    mid = int(sid.split("_")[1]); k = int(sid.split("_traj_")[1])
    pts = np.load(os.path.join(DATA, f"maze_{mid}_traj_{k}.npy")).T.astype(np.float64)
    map_used, _, _, status = resolver.resolve(mid, k)
    blocked = resolver.blocked(map_used)
    pts_m = np.stack([(pts[:, 0] + 5.0) / 0.1 * res, (pts[:, 1] + 5.0) / 0.1 * res], axis=1)
    sel = select_stations(pts_m, blocked, res, polygon_scale=0.4)
    st = pts_m[sel]
    ch = adapter.infer(blocked, st)
    polys = build_polytopes(t(ch.centres), t(ch.a), t(ch.b), t(ch.theta), t(blocked), float(res),
        region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m, radius_cap_m=1.0, refine=cfg.refine)
    regs = regions_from_polytopes(polys, seed_points=st, path_s=compute_cumulative_arclength(st), is_bridge=False)
    cf = [exact_region_collision_free(x, blocked, res) for x in regs]
    inside_start = [i for i, x in enumerate(regs) if np.all(x.A @ st[0] <= x.b + 1e-6)]
    inside_goal = [i for i, x in enumerate(regs) if np.all(x.A @ st[-1] <= x.b + 1e-6)]
    print(f"{sid} {status} stations={len(st)} regions={len(regs)} cf_false={cf.count(False)} "
          f"start_in={inside_start} goal_in={inside_goal} csv_ep={r['endpoint_failures']}")
