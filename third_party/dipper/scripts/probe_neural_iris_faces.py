import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import eval_bridge_large as E
from traj_map import MapResolver
from maze_pilot.neural_iris_adapter import NeuralIRISAdapter
from maze_pilot.stations import uniform_stations
DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1
resolver = MapResolver(DATA)
blocked = resolver.blocked(resolver.resolve(0, 0)[0])
traj = resolver.traj(0, 0)
pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
st = uniform_stations(pts, 1.0)
ad = NeuralIRISAdapter(crop_m=2.0, patch_size=128)
regs = ad.infer(blocked, st, RES)
areas = np.array([r.area() for r in regs])
faces = [len(r.A) for r in regs]
print("areas", np.round(areas, 3).tolist())
print("faces", faces)
for r in regs[:3]:
    print("centre", np.round(r.centre, 2), "a,b", round(r.a, 2), round(r.b, 2), "area", round(r.area(), 3), "nv", len(r.vertices))

j = 5
r = regs[j]
origin = np.array([st[j][0] - 1.0, st[j][1] - 1.0])
patch = ad.patch(blocked, RES, st[j])
Ap = r.A * ad.cell_m
bp = r.bias - r.A @ origin
fig, ax = plt.subplots(1, 2, figsize=(12, 6))
ax[0].imshow(patch, cmap="Greys", origin="lower")
for i in range(len(Ap)):
    x = np.array([0, 128])
    if abs(Ap[i][1]) > 1e-9:
        y = (bp[i] - Ap[i][0] * x) / Ap[i][1]
        ax[0].plot(x, y, lw=0.8)
ax[0].plot(r.centre[0] * 0 + (r.centre[0] - origin[0]) / ad.cell_m, (r.centre[1] - origin[1]) / ad.cell_m, "r+")
ax[0].set_xlim(0, 128); ax[0].set_ylim(0, 128); ax[0].set_title("patch + faces")
ax[1].imshow(blocked, cmap="Greys", extent=[0, 10, 10, 0])
ax[1].add_patch(plt.Polygon(r.vertices, closed=True, facecolor="tab:blue", alpha=0.4))
ax[1].plot(st[j][0], st[j][1], "r+", ms=10)
ax[1].plot(r.centre[0], r.centre[1], "yo", ms=5)
ax[1].set_xlim(st[j][0] - 2, st[j][0] + 2); ax[1].set_ylim(st[j][1] + 2, st[j][1] - 2)
out = E.ROOT.parent / "dipper" / "demo" / "bridge_viz" / "neural_iris_faces.png"
fig.tight_layout(); fig.savefig(out, dpi=110); print("saved", out)
