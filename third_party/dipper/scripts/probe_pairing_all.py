import sys, csv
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


def hits(mid, t):
    b = occ(mid)
    H, W = b.shape
    ci = np.floor((t[:, 0] + 5.0) / RES).astype(int).clip(0, W - 1)
    ri = np.floor((t[:, 1] + 5.0) / RES).astype(int).clip(0, H - 1)
    return int((b[ri, ci] > 0).sum())


ids = list(range(200, 250))
rows = []
for mid in ids:
    for k in range(100):
        p = DATA / f"maze_{mid}_traj_{k}.npy"
        if not p.exists():
            continue
        t = np.load(p).T.astype(np.float64)
        cand = {}
        for d in (-1, 0, 1):
            cand[mid + d] = hits(mid + d, t)
        best = min(cand, key=lambda m: (cand[m], abs(m - mid)))
        rows.append((mid, k, cand[mid - 1], cand[mid], cand[mid + 1], best))

import collections
shift = collections.Counter()
unresolved = 0
for mid, k, h_prev, h_own, h_next, best in rows:
    if min(h_prev, h_own, h_next) > 0:
        unresolved += 1
        continue
    if h_own == 0 and h_next > 0 and h_prev > 0:
        shift["own"] += 1
    elif h_prev == 0:
        shift["previous"] += 1
    elif h_next == 0:
        shift["next"] += 1
print("checked", len(rows), "trajectories over maps", ids[0], "-", ids[-1])
print("resolved by shift:", dict(shift), "unresolved (no zero-hit map in +-1):", unresolved)
by_k = collections.Counter(k for mid, k, hp, ho, hn, b in rows if hp == 0 and ho > 0)
print("k values that fit the previous map:", sorted(by_k.items())[:12])
by_k_own = collections.Counter(k for mid, k, hp, ho, hn, b in rows if ho == 0)
print("how many k per map fit their own map:", collections.Counter(by_k_own.values()))
