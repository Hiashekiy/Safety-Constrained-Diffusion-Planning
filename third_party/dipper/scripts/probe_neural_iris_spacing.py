"""Spacing sweep: coverage, adjacent overlap and wall leak for Neural-IRIS regions."""
import sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon
HERE = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import eval_bridge_large as E
from traj_map import MapResolver
from maze_pilot.neural_iris_adapter import NeuralIRISAdapter
from maze_pilot.stations import uniform_stations
DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1
SAMPLES = [(0, 0), (4813, 0), (9776, 0), (3372, 0)]


def coverage(regs, pts, step=0.02):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(np.ceil(s[-1] / step)) + 1, 2)
    ss = np.linspace(0.0, s[-1], n)
    samp = np.stack([np.interp(ss, s, pts[:, 0]), np.interp(ss, s, pts[:, 1])], axis=1)
    cov = np.zeros(n, dtype=bool)
    for r in regs:
        cov |= r.contains(samp)
    return float(cov.mean()), s[-1]


def wall_leak(regs, blocked, res):
    xs = np.arange(0, blocked.shape[1]) * res + res / 2
    ys = np.arange(0, blocked.shape[0]) * res + res / 2
    gx, gy = np.meshgrid(xs, ys)
    corners = np.stack([gx.ravel(), gy.ravel()], axis=1)
    wall = blocked.ravel() > 0
    wall_pts = corners[wall]
    leaks = 0
    for r in regs:
        if len(wall_pts):
            leaks += int(r.contains(wall_pts).sum())
    return leaks


resolver = MapResolver(DATA)
ad = NeuralIRISAdapter(crop_m=2.0, patch_size=128)
for spacing in [0.5, 0.75, 1.0, 1.25, 1.5]:
    rows = []
    for mid, k in SAMPLES:
        blocked = resolver.blocked(resolver.resolve(mid, k)[0])
        traj = resolver.traj(mid, k)
        pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
        st = uniform_stations(pts, spacing)
        regs = ad.infer(blocked, st, RES)
        frac, length = coverage(regs, pts)
        polys = [Polygon(r.vertices) for r in regs if r.vertices is not None and len(r.vertices) >= 3]
        ov = [polys[i].intersection(polys[i + 1]).area for i in range(len(polys) - 1)]
        leak = wall_leak(regs, blocked, RES)
        gaps = sum(1 for o in ov if o <= 1e-6)
        rows.append((len(st), 100 * frac, min(ov) if ov else 0.0, float(np.median(ov)) if ov else 0.0, gaps, leak))
    print("spacing=%.2f m" % spacing)
    for (mid, k), row in zip(SAMPLES, rows):
        print("   maze_%s: stations=%2d covered=%6.2f%% min_overlap=%.4f med_overlap=%.3f zero_overlap=%d wall_cells_inside=%d" % (
              mid, row[0], row[1], row[2], row[3], row[4], row[5]))
