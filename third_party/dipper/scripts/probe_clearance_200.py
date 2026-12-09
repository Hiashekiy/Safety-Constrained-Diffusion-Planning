import numpy as np, os
from pathlib import Path
from PIL import Image
from scipy.ndimage import distance_transform_edt
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")
RES = 0.1
def pick(n=200, seed=42):
    rng = np.random.default_rng(seed); occ, traj = {}, {}
    with os.scandir(ROOT) as it:
        for e in it:
            nm = e.name
            if nm.startswith("maze_occu_") and nm.endswith(".png"):
                occ[nm[10:-4]] = Path(e.path)
            elif nm.startswith("maze_") and "_traj_" in nm and nm.endswith(".npy"):
                traj.setdefault(nm[5:nm.index("_traj_")], []).append(Path(e.path))
    mids = sorted(occ.keys()); idx = rng.choice(len(mids), size=len(mids), replace=False)
    out = []
    for k in idx:
        mid = mids[int(k)]; ts = sorted(traj.get(mid, []))
        if not ts: continue
        tp = ts[int(rng.integers(0, len(ts)))]; a = np.load(tp)
        if a.ndim != 2 or a.shape[0] != 2 or a.shape[1] < 10: continue
        out.append((mid, occ[mid], tp, a))
        if len(out) >= n: break
    return out

samples = pick()
rows = []
for mid, png, tp, arr in samples:
    occ = np.asarray(Image.open(png), dtype=np.float32)
    if occ.ndim == 3: occ = occ[..., 0]
    wall = occ >= 50
    up = np.repeat(np.repeat(wall, 10, axis=0), 10, axis=1)
    dist = distance_transform_edt(~up) * (RES/10.0)
    c = np.clip(np.round((arr[0]+5)/RES).astype(int)*10, 0, dist.shape[1]-1)
    r = np.clip(np.round((arr[1]+5)/RES).astype(int)*10, 0, dist.shape[0]-1)
    d = dist[r, c]
    rows.append((mid, tp.name, float(d.min()), float(np.median(d)), int((d <= 0).sum())))
rows.sort(key=lambda x: x[2])
print("200 samples: min clearance of trajectory to wall cells (metres)")
print("clean (min>0):", sum(1 for r in rows if r[2] > 0), "/", len(rows))
print("with min==0:", sum(1 for r in rows if r[2] == 0))
print("lowest 8:")
for r in rows[:8]:
    print(f"  mid={r[0]} {r[1]} min={r[2]*1000:.1f}mm median={r[3]*1000:.1f}mm zero_pts={r[4]}")
clean = [r for r in rows if r[2] > 0]
print("clearance of clean samples: min=%.1fmm p10=%.1fmm median=%.1fmm" % (
    min(r[2] for r in clean)*1000,
    float(np.percentile([r[2] for r in clean],10))*1000,
    float(np.median([r[3] for r in clean]))*1000))

# integer-space ASCII check on a clean sample, no matplotlib involved
for mid, png, tp, arr in samples:
    if mid not in ("369","8937","7585"): continue
    occ = np.asarray(Image.open(png), dtype=np.float32)
    if occ.ndim == 3: occ = occ[..., 0]
    cc = np.clip(np.floor((arr[0]+5)/RES).astype(int), 0, 99)
    rr = np.clip(np.floor((arr[1]+5)/RES).astype(int), 0, 99)
    mark = {}
    for i,(r0,c0) in enumerate(zip(rr, cc)):
        mark[(int(r0),int(c0))] = "*"
    r_lo, r_hi = max(0, rr.min()-2), min(99, rr.max()+2)
    c_lo, c_hi = max(0, cc.min()-2), min(99, cc.max()+2)
    print(f"\n--- maze_{mid} integer cell grid rows {r_lo}..{r_hi} cols {c_lo}..{c_hi}  (*=traj cell, #=wall, .=free)")
    for r0 in range(r_lo, r_hi+1):
        line = "".join(("#" if occ[r0,c0] >= 50 else ".") if (r0,c0) not in mark else ("X" if occ[r0,c0] >= 50 else "*") for c0 in range(c_lo, c_hi+1))
        print("   ", line)
