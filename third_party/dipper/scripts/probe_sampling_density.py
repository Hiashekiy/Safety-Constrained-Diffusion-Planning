"""Station counts for several sampler settings on the four paired samples."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import eval_bridge_large as E
from traj_map import MapResolver
from ellipsenet.data.path_sampling import adaptive_indices, sample_spacing_stats

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1
SAMPLES = [("0", 0), ("4813", 0), ("9776", 0), ("3372", 0)]
VARIANTS = [
    ("full  ", dict(polygon_scale=1.0)),
    ("half  ", dict(polygon_scale=0.5)),
    ("gain.5", dict(polygon_scale=1.0, spacing_gain=0.5)),
    ("gain1 ", dict(polygon_scale=1.0, spacing_gain=1.0)),
]
resolver = MapResolver(DATA, window=3)
for mid, k in SAMPLES:
    m, *_ = resolver.resolve(int(mid), k)
    blocked = resolver.blocked(m)
    t = resolver.traj(int(mid), k)
    pts = np.stack([t[:, 0] + 5.0, t[:, 1] + 5.0], axis=1)
    row = [f"maze_{mid} pts={pts.shape[0]}"]
    for name, kw in VARIANTS:
        sr = adaptive_indices(pts, blocked, RES, num_rays=16, max_range=2.0, **kw)
        s = sample_spacing_stats(pts, sr.indices)
        row.append(f"{name}: n={sr.indices.size} med={s['gap_median_m']:.2f} max={s['gap_max_m']:.2f} deg={len(sr.degenerate)}")
    print(" | ".join(row))
