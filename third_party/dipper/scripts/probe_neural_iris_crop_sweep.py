"""Sweep the crop size: how do predicted ellipse size and region legality respond?"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import eval_bridge_large as E
from traj_map import MapResolver
from maze_pilot.neural_iris_adapter import NeuralIRISAdapter

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1

resolver = MapResolver(DATA)
blocked = resolver.blocked(resolver.resolve(0, 0)[0])
traj = resolver.traj(0, 0)
pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
st = np.array([pts[40], pts[120], pts[200]])
obs_cells = np.argwhere(blocked > 0) * RES

for crop in [1.0, 2.0, 3.0, 4.0, 8.0]:
    for patch in [64, 128]:
        if crop / patch < 0.02:
            continue
        ad = NeuralIRISAdapter(crop_m=crop, patch_size=patch)
        regs = ad.infer(blocked, st, RES)
        a_px = [r.a / ad.cell_m for r in regs]
        b_px = [r.b / ad.cell_m for r in regs]
        areas = [r.area() for r in regs]
        obs_in = [int(r.contains(obs_cells).sum()) for r in regs]
        verts = [0 if r.vertices is None else len(r.vertices) for r in regs]
        cov = [r.station_covered for r in regs]
        print("crop=%.1fm patch=%d cell=%.4f | a_px=%s b_px=%s | a_m=%s | area=%s | obs_in=%s verts=%s cov=%s" % (
            crop, patch, ad.cell_m,
            np.round(a_px, 1).tolist(), np.round(b_px, 1).tolist(),
            np.round([r.a for r in regs], 2).tolist(),
            np.round(areas, 2).tolist(), obs_in, verts, cov))
