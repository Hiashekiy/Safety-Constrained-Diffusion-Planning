"""Dump one 2 m crop, its predicted ellipse and region (patch space and world space)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[1] / "Neural-IRIS"))

import eval_bridge_large as E
from traj_map import MapResolver
from maze_pilot.neural_iris_adapter import NeuralIRISAdapter
from src.neural_iris.geometry import get_ellipse_points

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1


def main():
    resolver = MapResolver(DATA)
    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128)
    map_used = resolver.resolve(0, 0)[0]
    blocked = resolver.blocked(map_used)
    traj = resolver.traj(0, 0)
    pts = np.stack([traj[:, 0] + 5.0, traj[:, 1] + 5.0], axis=1)
    st = np.array([pts[40], pts[120], pts[200]])
    patches = [adapter.patch(blocked, RES, c) for c in st]
    regs = adapter.infer(blocked, st, RES)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for j in range(3):
        ax = axes[0, j]
        ax.imshow(patches[j], cmap="Greys", origin="lower")
        for i, v in enumerate(regs[j].vertices):
            pass
        ax.set_title("patch st%d  wall px = %d/16384" % (j, int((patches[j] > 0).sum())))
        ax2 = axes[1, j]
        ax2.imshow(blocked, cmap="Greys", extent=[0, blocked.shape[1] * RES, blocked.shape[0] * RES, 0], alpha=0.9)
        r = regs[j]
        if r.vertices is not None and len(r.vertices) >= 3:
            ax2.add_patch(plt.Polygon(r.vertices, closed=True, facecolor="tab:blue", alpha=0.35, edgecolor="blue"))
        ax2.plot(st[j][0], st[j][1], "r+", ms=12)
        ax2.plot(r.centre[0], r.centre[1], "yo", ms=4)
        th = np.linspace(0, 2 * np.pi, 200)
        ax2.plot(r.centre[0] + r.a * np.cos(th) * np.cos(r.theta) - r.b * np.sin(th) * np.sin(r.theta),
                 r.centre[1] + r.a * np.cos(th) * np.sin(r.theta) + r.b * np.sin(th) * np.cos(r.theta),
                 color="orange", lw=1.5)
        ax2.set_xlim(st[j][0] - 1.6, st[j][0] + 1.6)
        ax2.set_ylim(st[j][1] + 1.6, st[j][1] - 1.6)
        ax2.set_title("world: area=%.2f a=%.2f b=%.2f verts=%d" % (r.area(), r.a, r.b, len(r.vertices) if r.vertices is not None else 0))
    out = E.ROOT.parent / "dipper" / "demo" / "bridge_viz" / "neural_iris_probe.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print("saved", out)
    print("patch wall pixel counts", [int((pt > 0).sum()) for pt in patches])


if __name__ == "__main__":
    main()
