"""Reproduce the 80-station Neural-IRIS sampling numbers on the four paired samples."""
import sys, time
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from safety_diffusion.sampling import fixed_count_stations, NeuralIRISAdapter
from safety_diffusion.data import MapResolver
from safety_diffusion.data.gauge_dataset import trajectory_window
from safety_diffusion.geometry.regions import ORIGINAL_REGION_COUNT, REGION_LENGTH

DATA = root / "data" / "data_20230908-113959_10k_maps_100_traj"
PAIRS = [(0, 0), (4813, 0), (9776, 0), (3372, 0)]
MAP_OFFSET = 5.0  # adapter indexes the map from (0,0); world coordinates start at -5 m


def path_coverage(regs, pts, step=0.02):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(np.ceil(s[-1] / step)) + 1, 2)
    ss = np.linspace(0.0, s[-1], n)
    samp = np.stack([np.interp(ss, s, pts[:, 0]), np.interp(ss, s, pts[:, 1])], axis=1)
    covered = np.zeros(len(samp), dtype=bool)
    for r in regs:
        covered |= r.contains(samp)
    ds = s[-1] / (n - 1)
    gaps, start = [], None
    for i, c in enumerate(covered):
        if not c and start is None:
            start = i
        elif c and start is not None:
            gaps.append((start, i))
            start = None
    if start is not None:
        gaps.append((start, n - 1))
    return s[-1], covered.mean(), [l for l in [(b - a) * ds for a, b in gaps] if l > 0.05]


res = MapResolver(DATA)
adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")
print("%-20s %8s %9s %5s %10s %10s %5s %8s %11s %6s" % (
    "pair", "stations", "covered%", "gaps", "ovl_med", "ovl_min", "zero", "area_med", "station_cov", "ms"))
for mid, k in PAIRS:
    map_used, hits_own, _, status = res.resolve(mid, k)
    blocked = res.blocked(map_used)
    pts = trajectory_window(res.traj(mid, k), REGION_LENGTH) + MAP_OFFSET
    st = fixed_count_stations(pts, ORIGINAL_REGION_COUNT)
    t0 = time.time()
    regs = adapter.infer(blocked, st, resolution_m=0.1, batch_size=64)
    ms = 1000 * (time.time() - t0)
    length, frac, gaps = path_coverage(regs, pts)
    polys = [Polygon(r.vertices) if r.vertices is not None and len(r.vertices) >= 3 else None for r in regs]
    ov = [polys[i].intersection(polys[i + 1]).area for i in range(len(polys) - 1)
          if polys[i] is not None and polys[i + 1] is not None]
    print("%-20s %8d %9.2f %5d %10.3f %10.3f %5d %8.2f %11.2f %6.0f" % (
        "maze_%d->%d(%s)" % (mid, map_used, status[0]), len(regs), 100 * frac, len(gaps),
        float(np.median(ov)), float(np.min(ov)), sum(1 for o in ov if o <= 1e-6),
        float(np.median([r.area() for r in regs])),
        float(np.mean([r.station_covered for r in regs])), ms))
    print("   path=%.2f m  gaps=%s" % (length, np.round(gaps, 2).tolist()))
