import sys
import numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import eval_bridge_large as E

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1
_cache = {}


def occ(mid):
    if mid not in _cache:
        _cache[mid] = (np.asarray(E.read_occupancy(DATA / f"maze_occu_{mid}.png")) >= 50).astype(np.uint8)
    return _cache[mid]


def traj(mid, k):
    return np.load(sorted(DATA.glob(f"maze_{mid}_traj_{k}.npy"))[0]).T.astype(np.float64)


def hits(blocked, t):
    H, W = blocked.shape
    ci = np.floor((t[:, 0] + 5.0) / RES).astype(int).clip(0, W - 1)
    ri = np.floor((t[:, 1] + 5.0) / RES).astype(int).clip(0, H - 1)
    return int((blocked[ri, ci] > 0).sum())


ids = [str(i) for i in range(300, 330)]
for k in (0, 1, 2, 3, 4, 5):
    same = prev = 0
    total = 0
    for mid in ids:
        try:
            t = traj(mid, k)
        except Exception:
            continue
        total += 1
        same += int(hits(occ(mid), t) == 0)
        prev += int(hits(occ(str(int(mid) - 1)), t) == 0)
    print(f"traj_{k}: own {same}/{total}, previous {prev}/{total}")

# is traj_0(N) literally a copy of traj_0(N-1)?
mid = "4813"
a = traj(mid, 0)
b = traj(str(int(mid) - 1), 0)
print("shapes", a.shape, b.shape, "identical:", a.shape == b.shape and bool(np.allclose(a, b)))
