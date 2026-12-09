import numpy as np
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
conf = [("4813","41"),("7516","0"),("9776","0"),("365","70"),("5399","72"),("3372","58")]
clean = [("369","40"),("742","43"),("498","59"),("1327","78"),("7585","39"),("1972","56")]
res = 0.1
def load(mid, k):
    occ = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    if occ.ndim == 3: occ = occ[...,0]
    return occ, np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
def count(occ, arr, dx, dy, mode="centre"):
    H, W = occ.shape
    off = 0.0 if mode == "centre" else -0.5
    c = np.floor((arr[0]+5)/res + off + dx).astype(int)
    r = np.floor((arr[1]+5)/res + off + dy).astype(int)
    c = np.clip(c, 0, W-1); r = np.clip(r, 0, H-1)
    return int((occ[r, c] >= 50).sum())
data_c = [load(*s) for s in conf]
data_k = [load(*s) for s in clean]
best = []
for mode in ("centre", "edge"):
    for dx in np.arange(-1.0, 1.01, 0.1):
        for dy in np.arange(-1.0, 1.01, 0.1):
            hc = sum(count(o, a, dx, dy, mode) for o, a in data_c)
            hk = sum(count(o, a, dx, dy, mode) for o, a in data_k)
            best.append((hc+hk, hc, hk, mode, round(float(dx),2), round(float(dy),2)))
best.sort()
print("top 10 offsets by total hits over 6 conflict + 6 clean samples")
for b in best[:10]:
    print("  total=%d conflict=%d clean=%d mode=%s dx=%.1f dy=%.1f cells" % b)
print("baseline centre dx=0 dy=0 -> conflict=%d clean=%d" % (
    sum(count(o,a,0,0) for o,a in data_c), sum(count(o,a,0,0) for o,a in data_k)))
