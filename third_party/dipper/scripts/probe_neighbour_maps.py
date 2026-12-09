import numpy as np
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
def h(occ, arr):
    H, W = occ.shape
    ci = np.clip(np.floor((arr[0]+5)/0.1-0.5).astype(int),0,W-1)
    ri = np.clip(np.floor((arr[1]+5)/0.1-0.5).astype(int),0,H-1)
    return int((occ[ri,ci] >= 50).sum())
for mid, k in [("9776","0"),("7516","0")]:
    arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
    line = []
    for nb in range(int(mid)-3, int(mid)+4):
        p = ROOT/f"maze_occu_{nb}.png"
        if not p.is_file(): continue
        occ = np.asarray(Image.open(p), dtype=np.float32)
        if occ.ndim == 3: occ = occ[...,0]
        line.append(f"{nb}:{h(occ,arr)}")
    print(f"traj {mid}_{k} hits per candidate map ->", " ".join(line))
