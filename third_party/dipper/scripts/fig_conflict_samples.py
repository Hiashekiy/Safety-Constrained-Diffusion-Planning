import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
OUT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\demo\bridge_eval")
ids = [("4813","41"),("7516","0"),("9776","0"),("365","70"),("5399","72"),("742","43"),
       ("7384","73"),("1112","5"),("5266","17"),("498","59"),("8937","2"),("4239","68"),
       ("7585","39"),("5257","11"),("6657","10"),("1327","78"),("1972","56"),("5381","76"),
       ("3372","58"),("7756","74"),("5261","77")]
res = 0.1
def depth_m(px, py, occ):
    H, W = occ.shape
    c = (px + 5.0)/res - 0.5; r = (py + 5.0)/res - 0.5
    ci = int(np.clip(np.floor(c + 0.5), 0, W-1)); ri = int(np.clip(np.floor(r + 0.5), 0, H-1))
    if occ[ri, ci] < 50: return 0.0
    d = min(c - (ci - 0.5), (ci + 0.5) - c, r - (ri - 0.5), (ri + 0.5) - r)
    return max(d, 0.0) * res
rows = []
for mid, k in ids:
    occ = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    if occ.ndim == 3: occ = occ[...,0]
    arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
    h = np.array([depth_m(float(x), float(y), occ) > 0 for x, y in zip(arr[0], arr[1])])
    d = [depth_m(float(x), float(y), occ) for x, y in zip(arr[0], arr[1])]
    dd = max(d) if d else 0.0
    rows.append((mid, k, arr, occ, h, dd))
print("per-sample: hits and deepest penetration (mm)")
for mid, k, arr, occ, h, dd in rows:
    print(f"  mid={mid} N={arr.shape[1]} hits={int(h.sum())} depth_max={dd*1000:.1f}mm")

fig, axes = plt.subplots(5, 5, figsize=(22, 22))
for ax, (mid, k, arr, occ, h, dd) in zip(axes.ravel(), rows):
    H, W = occ.shape
    ext = (-5, 5, -5, 5)
    ax.imshow(occ, cmap="gray_r", origin="lower", extent=ext, interpolation="nearest", vmin=0, vmax=100)
    ax.plot(arr[0], arr[1], "-", color="tab:blue", lw=1.0)
    ax.plot(arr[0][0], arr[1][0], "s", color="green", ms=5)
    ax.plot(arr[0][-1], arr[1][-1], "^", color="purple", ms=5)
    if h.any():
        ax.plot(arr[0][h], arr[1][h], "o", mfc="none", mec="red", ms=9, mew=1.6)
    ax.set_title(f"maze_{mid} traj_{k}  hits={int(h.sum())}  maxdepth={dd*1000:.1f}mm", fontsize=8)
    ax.set_xlim(-5,5); ax.set_ylim(-5,5); ax.tick_params(labelsize=6)
fig.suptitle("labelled trajectory vs maze_occu_ map (red = point inside a 100-valued cell)", fontsize=13)
fig.tight_layout(rect=[0,0,1,0.97])
p = OUT/"conflict_samples.png"
fig.savefig(p, dpi=95)
print("saved", p)
