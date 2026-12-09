import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import eval_bridge_large as E

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1


def point_to_square(p, r0, c0, res):
    lo_x, hi_x = c0 * res, (c0 + 1) * res
    lo_y, hi_y = r0 * res, (r0 + 1) * res
    dx = max(lo_x - p[0], 0.0, p[0] - hi_x)
    dy = max(lo_y - p[1], 0.0, p[1] - hi_y)
    return float(np.hypot(dx, dy))


def depth_into_walls(blocked, pts, res):
    """Shortest distance from each point to the free set, i.e. how deep it sits in a wall."""
    H, W = blocked.shape
    out = np.zeros(len(pts))
    for k, p in enumerate(pts):
        r = int(np.floor(p[1] / res))
        c = int(np.floor(p[0] / res))
        best = np.inf
        for rr in range(max(0, r - 3), min(H, r + 4)):
            for cc in range(max(0, c - 3), min(W, c + 4)):
                if blocked[rr, cc] == 0:
                    best = min(best, point_to_square(p, rr, cc, res))
        out[k] = best
    return out


mid = "4813"
occ = E.read_occupancy(DATA / f"maze_occu_{mid}.png")
blocked = (np.asarray(occ) >= 50).astype(np.uint8)
traj = np.load(sorted(DATA.glob(f"maze_{mid}_traj_*.npy"))[0]).T.astype(np.float64)
H, W = blocked.shape
pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
ci = np.floor(pts[:, 0] / RES).astype(int).clip(0, W - 1)
ri = np.floor(pts[:, 1] / RES).astype(int).clip(0, H - 1)
inside = blocked[ri, ci] > 0
depth = np.where(inside, depth_into_walls(blocked, pts, RES), 0.0)
idx = np.nonzero(inside)[0]
print(f"traj_0: N={len(pts)} points_in_wall={int(inside.sum())}")
print("in-wall indices:", idx.tolist())
print("depth mm:", [round(float(depth[i]) * 1000, 1) for i in idx])
print(f"max depth = {depth[inside].max()*1000:.1f} mm, median = {np.median(depth[inside])*1000:.1f} mm")

order = np.argsort(-depth)
order = [int(i) for i in order if depth[i] > 0][:4]
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, k in zip(axes.ravel(), order):
    cx, cy = pts[k]
    ax.imshow(blocked, cmap="Greys", extent=[0, W * RES, H * RES, 0], alpha=0.85, interpolation="nearest")
    ax.plot(pts[:, 0], pts[:, 1], color="crimson", lw=1.0, ls="--", zorder=4, alpha=0.55)
    ax.plot(pts[max(0, k - 8):k + 9, 0], pts[max(0, k - 8):k + 9, 1], color="tab:blue", lw=2.2, zorder=5)
    ax.scatter([cx], [cy], s=90, facecolors="none", edgecolors="red", linewidths=1.6, zorder=6)
    ax.set_xlim(cx - 0.6, cx + 0.6)
    ax.set_ylim(cy + 0.6, cy - 0.6)
    ax.set_title(f"index {k}: ({cx-5:.2f}, {cy-5:.2f}) m, inside a wall cell, {depth[k]*1000:.0f} mm past the free edge", fontsize=8)
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)
fig.suptitle(f"maze_{mid} traj_0: every intrusion is one or two samples deep at a wall corner", fontsize=10)
fig.tight_layout()
out = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\demo\bridge_viz\crossings_4813.png"
fig.savefig(out, dpi=130)
print("saved", out)
