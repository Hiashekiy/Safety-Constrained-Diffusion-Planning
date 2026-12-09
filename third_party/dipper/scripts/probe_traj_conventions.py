import sys, numpy as np
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
cases = [("5399","72"),("4813","41"),("7516","0"),("365","70"),("9776","0"),("2214","98"),("3372","58")]

def occ_of(mid):
    a = np.asarray(Image.open(ROOT/f"maze_occu_{mid}.png"), dtype=np.float32)
    return a[..., 0] if a.ndim == 3 else a

def hits(occ, arr, mode):
    H, W = occ.shape
    x, y = arr[0], arr[1]
    if mode == "edge_floor":
        ci = np.floor((x+5)/0.1); ri = np.floor((y+5)/0.1)
    elif mode == "centre_floor":
        ci = np.floor((x+5)/0.1 - 0.5); ri = np.floor((y+5)/0.1 - 0.5)
    elif mode == "centre_round":
        ci = np.round((x+5)/0.1 - 0.5); ri = np.round((y+5)/0.1 - 0.5)
    elif mode == "swap_centre_round":
        ci = np.round((y+5)/0.1 - 0.5); ri = np.round((x+5)/0.1 - 0.5)
    ci = np.clip(ci.astype(int), 0, W-1); ri = np.clip(ri.astype(int), 0, H-1)
    return (occ[ri, ci] >= 50)

for mid, k in cases:
    occ = occ_of(mid); arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
    line = [f"mid={mid} N={arr.shape[1]}"]
    for mode in ("edge_floor","centre_floor","centre_round","swap_centre_round"):
        line.append(f"{mode}={int(hits(occ,arr,mode).sum())}")
    print("  ".join(line))

mid, k = "4813", "41"
occ = occ_of(mid); arr = np.load(ROOT/f"maze_{mid}_traj_{k}.npy")
for mode in ("edge_floor","centre_floor","centre_round"):
    h = hits(occ, arr, mode)
    idxs = np.where(h)[0]
    print(mode, "hit idx", idxs.tolist()[:12])
    for i in idxs[:4]:
        print("   s=%d xy=(%.3f,%.3f)" % (i, arr[0,i], arr[1,i]))
# neighbourhood ascii for edge_floor hit
h = hits(occ, arr, "edge_floor")
i = int(np.where(h)[0][0])
cx, cy = arr[0,i], arr[1,i]
c0 = int(np.floor((cx+5)/0.1)); r0 = int(np.floor((cy+5)/0.1))
print("ascii around", (r0,c0), "rows", r0-3, r0+4, "cols", c0-3, c0+4)
grid = occ[max(0,r0-3):r0+4, max(0,c0-3):c0+4]
seg = {int(np.floor((arr[0,j]+5)/0.1)) * 1000 + int(np.floor((arr[1,j]+5)/0.1)) for j in range(arr.shape[1])}
for rr in range(max(0,r0-3), r0+4):
    line = ""
    for cc in range(max(0,c0-3), c0+4):
        ch = "#" if occ[rr,cc] >= 50 else "."
        if rr*1000+cc in seg: ch = "o" if ch == "." else "X"
        line += ch
    print("   ", line)
