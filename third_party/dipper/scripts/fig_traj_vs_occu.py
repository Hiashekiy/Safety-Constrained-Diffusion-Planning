import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
OUT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\demo\bridge_eval")
OUT.mkdir(parents=True, exist_ok=True)
cases = [("4813","41"),("9776","0"),("7516","0"),("369","40")]
fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
for ax, (mid, k) in zip(axes, cases):
    occ = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    if occ.ndim == 3: occ = occ[...,0]
    arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
    ax.imshow(occ, cmap="gray_r", origin="lower", extent=(-5,5,-5,5), interpolation="nearest")
    ax.plot(arr[0], arr[1], "-", color="tab:blue", lw=1.2, label="labelled traj")
    ci = np.clip(np.floor((arr[0]+5)/0.1).astype(int), 0, occ.shape[1]-1)
    ri = np.clip(np.floor((arr[1]+5)/0.1).astype(int), 0, occ.shape[0]-1)
    h = occ[ri, ci] >= 50
    if h.any():
        ax.plot(arr[0][h], arr[1][h], "o", color="red", ms=5, label=f"in wall ({int(h.sum())})")
    ax.set_title(f"maze_{mid} traj_{k}  N={arr.shape[1]}  hits={int(h.sum())}", fontsize=9)
    ax.set_xlim(-5,5); ax.set_ylim(-5,5); ax.legend(fontsize=7)
fig.tight_layout()
p = OUT/"traj_vs_occu.png"
fig.savefig(p, dpi=130)
print("saved", p)
