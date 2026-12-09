import numpy as np, os
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
ids = ["7384","5399","742","1112","5266","498","8937","4813","4239","7585","5257","7516","6657","1327","1972","365","5381","9776","3372","7756","5261"]
for mid in ids:
    occ = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    if occ.ndim == 3: occ = occ[...,0]
    H, W = occ.shape
    files = sorted(ROOT.glob(f"maze_{mid}_traj_*.npy"))
    for p in files:
        a = np.load(p)
        ci = np.clip(np.floor((a[0]+5)/0.1-0.5).astype(int),0,W-1)
        ri = np.clip(np.floor((a[1]+5)/0.1-0.5).astype(int),0,H-1)
        h = occ[ri,ci] >= 50
        if h.any():
            idx = np.where(h)[0]; N = a.shape[1]
            frac_end = float(np.mean(idx >= N-4)); frac_start = float(np.mean(idx <= 3))
            print(f"mid={mid} {p.name} N={N} hits={idx.tolist()} at_end={frac_end:.2f} at_start={frac_start:.2f}")
