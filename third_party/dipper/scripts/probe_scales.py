import json, sys
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import eval_bridge_large as E
import numpy as np, torch
from ellipsenet.assets import default_checkpoint

st = torch.load(default_checkpoint(), map_location="cpu", weights_only=False)
cfg = st["cfg"]
print("model:", json.dumps({k: cfg["model"][k] for k in ("shape_a_min_m","shape_a_max_m","shape_b_min_m","ch","occ_token_spacing_m","candidate_ray_margin_m")}))
print("data:", json.dumps({k: cfg["data"][k] for k in ("lidar_rays","d_clip","lidar_max_range_m") if k in cfg["data"]}))
print("data keys:", sorted(cfg["data"].keys()))

from maze_pilot.pse_adapter import PSEAdapter, LIDAR_MAX_RANGE_M, LIDAR_RAYS
from traj_map import MapResolver

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
res = MapResolver(DATA)
ad = PSEAdapter(resolution_m=0.1, device="cpu")
print("adapter lidar:", LIDAR_RAYS, "rays,", LIDAR_MAX_RANGE_M, "m")
for mid in (0, 4813):
    used, own, hits, status = res.resolve(mid, 0)
    blocked = res.blocked(used)
    t = res.traj(mid, 0)
    pts = np.stack([t[:, 0] + 5.0, t[:, 1] + 5.0], axis=1)
    ch = ad.infer(blocked, pts)
    a, b = ch.a, ch.b
    d = np.hypot(ch.centres[:, 0] - pts[:, 0], ch.centres[:, 1] - pts[:, 1])
    print(f"maze_{mid} (map {used}, {status}) N={len(a)}")
    print("  a [m]: min %.2f  q25 %.2f  median %.2f  q75 %.2f  max %.2f" % (a.min(), np.quantile(a,.25), np.median(a), np.quantile(a,.75), a.max()))
    print("  b [m]: min %.2f  q25 %.2f  median %.2f  q75 %.2f  max %.2f" % (b.min(), np.quantile(b,.25), np.median(b), np.quantile(b,.75), b.max()))
    print("  centre offset from station [m]: median %.2f  max %.2f" % (np.median(d), d.max()))
    rad = float(max(a.max(), b.max())) + 3.0
    hc = max(int(np.ceil(rad/0.1)), 4)
    print("  window radius %.2f m -> cap half-size %d cells = %.1f m, usable cap %.1f m" % (rad, hc, hc*0.1, hc*0.1-0.02))
