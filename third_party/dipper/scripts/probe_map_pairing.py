import sys
import numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import eval_bridge_large as E

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1


def occ(mid):
    return (np.asarray(E.read_occupancy(DATA / f"maze_occu_{mid}.png")) >= 50).astype(np.uint8)


def traj(mid, k):
    return np.load(sorted(DATA.glob(f"maze_{mid}_traj_{k}.npy"))[0]).T.astype(np.float64)


def hits(blocked, t):
    H, W = blocked.shape
    ci = np.floor((t[:, 0] + 5.0) / RES).astype(int).clip(0, W - 1)
    ri = np.floor((t[:, 1] + 5.0) / RES).astype(int).clip(0, H - 1)
    return int((blocked[ri, ci] > 0).sum())


for mid, k in [("4813", 0), ("9776", 0), ("7516", 0), ("3372", 0)]:
    t = traj(mid, k)
    row = []
    for delta in range(-3, 4):
        other = str(int(mid) + delta)
        try:
            row.append(f"{other}:{hits(occ(other), t)}")
        except Exception:
            row.append(f"{other}:-")
    print(f"maze_{mid} traj_{k} (N={len(t)}) hits per candidate map: " + "  ".join(row))

# how common is an exact-off-by-one pairing across a random slice?
import random
random.seed(0)
ids = random.sample(range(1, 9999), 40)
own_ok = 0
prev_zero = 0
for i in ids:
    try:
        t = traj(str(i), 0)
        o = occ(str(i))
    except Exception:
        continue
    if hits(o, t) == 0:
        own_ok += 1
    prev_zero += int(hits(occ(str(i - 1)), t) == 0)
print(f"random 40 maps: own-map zero-conflict = {own_ok}/40, previous-map zero-conflict = {prev_zero}/40")
