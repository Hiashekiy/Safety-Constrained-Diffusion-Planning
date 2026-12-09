import numpy as np
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
cases = [("5399","72"),("4813","41"),("7516","0"),("365","70"),("9776","0"),("2214","98"),("3372","58"),("369","40")]

def hits(occ, arr, dx=0, dy=0, flip=False, trans=False):
    H, W = occ.shape
    x, y = arr[0], arr[1]
    if trans: x, y = y, x
    ci = np.floor((x+5)/0.1 - 0.5) + dx
    ri = np.floor((y+5)/0.1 - 0.5) + dy
    if flip: ri = (H-1) - ri
    ci = np.clip(ci.astype(int), 0, W-1); ri = np.clip(ri.astype(int), 0, H-1)
    return int((occ[ri, ci] >= 50).sum())

for mid, k in cases:
    occ = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    if occ.ndim == 3: occ = occ[...,0]
    arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
    base = hits(occ, arr)
    best = (base, 0, 0)
    for dx in range(-2,3):
        for dy in range(-2,3):
            h = hits(occ, arr, dx, dy)
            if h < best[0]: best = (h, dx, dy)
    fl = hits(occ, arr, flip=True); tr = hits(occ, arr, trans=True)
    print(f"mid={mid} N={arr.shape[1]} base={base} bestshift(dx={best[1]},dy={best[2]})={best[0]} flip={fl} transpose={tr}")
    # hit positions relative to trajectory ends
    H, W = occ.shape
    ci = np.clip(np.floor((arr[0]+5)/0.1-0.5).astype(int),0,W-1)
    ri = np.clip(np.floor((arr[1]+5)/0.1-0.5).astype(int),0,H-1)
    idx = np.where(occ[ri,ci] >= 50)[0]
    print("   hit idx:", idx.tolist()[:20], "of", arr.shape[1])
