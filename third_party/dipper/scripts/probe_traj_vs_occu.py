import sys, numpy as np
from pathlib import Path
from PIL import Image
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")

def pick(n=200, seed=42):
    import os
    rng = np.random.default_rng(seed)
    occ, traj = {}, {}
    with os.scandir(ROOT) as it:
        for e in it:
            nm = e.name
            if nm.startswith("maze_occu_") and nm.endswith(".png"):
                occ[nm[len("maze_occu_"):-len(".png")]] = Path(e.path)
            elif nm.startswith("maze_") and "_traj_" in nm and nm.endswith(".npy"):
                traj.setdefault(nm[len("maze_"):nm.index("_traj_")], []).append(Path(e.path))
    mids = sorted(occ.keys())
    idx = rng.choice(len(mids), size=len(mids), replace=False)
    out = []
    for k in idx:
        mid = mids[int(k)]
        ts = sorted(traj.get(mid, []))
        if not ts: continue
        tp = ts[int(rng.integers(0, len(ts)))]
        a = np.load(tp)
        if a.ndim != 2 or a.shape[0] != 2 or a.shape[1] < 10: continue
        out.append((mid, occ[mid], tp, a))
        if len(out) >= n: break
    return out

first = True
rows = []
for mid, png, tp, arr in pick():
    if first:
        im = np.asarray(Image.open(png))
        print("PNG", png.name, "dtype", im.dtype, "shape", im.shape)
        u, c = np.unique(im, return_counts=True)
        print("unique values:", list(zip(u.tolist()[:12], c.tolist()[:12])), "n_unique", len(u))
        print("traj npy", tp.name, "shape", arr.shape, "dtype", arr.dtype,
              "x", round(float(arr[0].min()),3), round(float(arr[0].max()),3),
              "y", round(float(arr[1].min()),3), round(float(arr[1].max()),3))
        first = False
    occ = np.asarray(Image.open(png), dtype=np.float32)
    if occ.ndim == 3: occ = occ[..., 0]
    H, W = occ.shape
    col = (arr[0] + 5.0) / 0.1
    row = (arr[1] + 5.0) / 0.1
    ci = np.clip(np.floor(col).astype(int), 0, W - 1)
    ri = np.clip(np.floor(row).astype(int), 0, H - 1)
    v = occ[ri, ci]
    lethal = int((v >= 99.5).sum()); mid50 = int(((v >= 50) & (v < 99.5)).sum())
    low = int(((v > 0) & (v < 50)).sum()); free = int((v == 0).sum())
    rows.append((mid, tp.name, arr.shape[1], free, low, mid50, lethal, float(v.max())))

tot = len(rows)
print("samples", tot)
print("with lethal hits:", sum(1 for r in rows if r[6] > 0))
print("with 50<=v<99.5 hits:", sum(1 for r in rows if r[5] > 0))
print("with 0<v<50 hits:", sum(1 for r in rows if r[4] > 0))
for r in rows:
    if r[6] > 0 or r[5] > 0 or r[4] > 0:
        print("mid=%s %s N=%d free=%d low=%d mid=%d lethal=%d vmax=%.0f" % r)
