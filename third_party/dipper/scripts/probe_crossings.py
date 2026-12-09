import sys
import numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import eval_bridge_large as E

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1


def load(mid, k=0):
    occ = E.read_occupancy(DATA / f"maze_occu_{mid}.png")
    blocked = (np.asarray(occ) >= 50).astype(np.uint8)
    tp = sorted(DATA.glob(f"maze_{mid}_traj_{k}.npy"))
    traj = np.load(tp[0]).T.astype(np.float64)
    return blocked, traj


def hits(blocked, traj, mode):
    H, W = blocked.shape
    x = traj[:, 0] + 5.0
    y = traj[:, 1] + 5.0
    if mode == "identity":
        cc, rr = x, y
    elif mode == "transpose":
        cc, rr = y, x
    elif mode == "flip_y":
        cc, rr = x, 10.0 - y
    else:
        cc, rr = y, 10.0 - x
    ci = np.floor(cc / RES).astype(int).clip(0, W - 1)
    ri = np.floor(rr / RES).astype(int).clip(0, H - 1)
    inside = blocked[ri, ci] > 0
    return int(inside.sum()), len(traj)


def segment_crossings(blocked, traj, mode):
    """Count polyline segments that touch a blocked cell, sampled at 1 mm."""
    H, W = blocked.shape
    x = traj[:, 0] + 5.0
    y = traj[:, 1] + 5.0
    if mode == "transpose":
        cc, rr = y, x
    else:
        cc, rr = x, y
    bad = 0
    for a in range(len(traj) - 1):
        n = max(2, int(np.hypot(cc[a+1]-cc[a], rr[a+1]-rr[a]) / 0.001))
        t = np.linspace(0, 1, n)
        sx = cc[a] + t * (cc[a+1] - cc[a])
        sy = rr[a] + t * (rr[a+1] - rr[a])
        ci = np.floor(sx / RES).astype(int).clip(0, W - 1)
        ri = np.floor(sy / RES).astype(int).clip(0, H - 1)
        if (blocked[ri, ci] > 0).any():
            bad += 1
    return bad


ids = ["4813", "0", "9776", "3372", "365", "5399"]
for mid in ids:
    blocked, traj = load(mid, 0)
    row = [f"maze_{mid} traj_0 N={len(traj)}"]
    for mode in ("identity", "transpose", "flip_y", "transpose_flip"):
        n_in, n = hits(blocked, traj, mode)
        row.append(f"{mode}={n_in}/{n}")
    print("  ".join(row))
    for mode in ("identity", "transpose"):
        print(f"    segments touching a wall ({mode}): {segment_crossings(blocked, traj, mode)} / {len(traj)-1}")
