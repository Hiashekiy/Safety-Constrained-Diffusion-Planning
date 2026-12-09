import numpy as np, os
from pathlib import Path
from PIL import Image
ROOT = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\data\data_20230908-113959_10k_maps_100_traj\data_20230908-113959_10k_maps_100_traj")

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

def hits(occ, arr):
    H, W = occ.shape
    ci = np.clip(np.floor((arr[0]+5)/0.1-0.5).astype(int),0,W-1)
    ri = np.clip(np.floor((arr[1]+5)/0.1-0.5).astype(int),0,H-1)
    return int((occ[ri,ci] >= 50).sum())

def load_occ(mid):
    p = ROOT/f"maze_occu_{mid}.png"
    if not p.is_file(): return None
    a = np.asarray(Image.open(p), dtype=np.float32)
    return a[...,0] if a.ndim == 3 else a

rows = []
for mid, png, tp, arr in pick():
    occ = np.asarray(Image.open(png), dtype=np.float32)
    if occ.ndim == 3: occ = occ[...,0]
    h0 = hits(occ, arr)
    prev = load_occ(int(mid)-1); h1 = hits(prev, arr) if prev is not None else -1
    nxt = load_occ(int(mid)+1); h2 = hits(nxt, arr) if nxt is not None else -1
    rows.append((mid, tp.name, h0, h1, h2))

def stat(name, key):
    z = sum(1 for r in rows if r[key] == 0)
    print(f"{name}: zero-hit {z}/{len(rows)}, pos-hit {sum(1 for r in rows if r[key] > 0)}, total {sum(r[key] for r in rows if r[key] > 0)}")
stat("own map  (occu_mid)", 2)
stat("prev map (occu_mid-1)", 3)
stat("next map (occu_mid+1)", 4)
print("conflict (own>0) samples:")
for r in rows:
    if r[2] > 0:
        print("  mid=%s %s own=%d prev=%d next=%d" % r)
