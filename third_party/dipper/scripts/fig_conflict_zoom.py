import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data__x")
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
OUT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\demo\bridge_eval")
res = 0.1
conf = [("4813","41"),("7516","0"),("9776","0"),("365","70"),("5399","72"),("3372","58")]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (mid, k) in zip(axes.ravel(), conf):
    occ = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    if occ.ndim == 3: occ = occ[...,0]
    arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
    H, W = occ.shape
    c = np.floor((arr[0]+5)/res - 0.5).astype(int); r = np.floor((arr[1]+5)/res - 0.5).astype(int)
    c = np.clip(c,0,W-1); r = np.clip(r,0,H-1)
    h = occ[r,c] >= 50
    ax.imshow(occ, cmap="gray_r", origin="lower", extent=(-5,5,-5,5), interpolation="nearest", vmin=0, vmax=100)
    ax.plot(arr[0], arr[1], "-", color="tab:blue", lw=1.3, label="labelled traj")
    ax.plot(arr[0][h], arr[1][h], "o", mfc="none", mec="red", ms=11, mew=1.8, label=f"in wall cell ({int(h.sum())})")
    hx, hy = arr[0][h], arr[1][h]
    if h.any():
        cx, cy = float(np.mean(hx)), float(np.mean(hy))
        m = max(0.6, 3*max(float(hx.max()-hx.min()), float(hy.max()-hy.min())))
        ax.set_xlim(cx-m, cx+m); ax.set_ylim(cy-m, cy+m)
    ax.set_title(f"maze_{mid} traj_{k}: {int(h.sum())} of {arr.shape[1]} points in wall", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("x [m]", fontsize=8); ax.set_ylabel("y [m]", fontsize=8)
fig.tight_layout()
p = OUT/"conflict_zoom.png"
fig.savefig(p, dpi=120)
print("saved", p)
for mid, k in conf:
    occ = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
    c = np.clip(np.floor((arr[0]+5)/res-0.5).astype(int),0,99); r = np.clip(np.floor((arr[1]+5)/res-0.5).astype(int),0,99)
    h = occ[r,c] >= 50
    print(f"mid={mid} traj={k} pts:", [(round(float(x),3), round(float(y),3)) for x,y in zip(arr[0][h], arr[1][h])][:8])
