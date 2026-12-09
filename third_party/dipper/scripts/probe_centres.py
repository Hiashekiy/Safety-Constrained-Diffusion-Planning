import sys
import numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import viz_regions_native as V
from maze_pilot.pse_adapter import PSEAdapter
b, p = V.load("0")
a = PSEAdapter(resolution_m=0.1, device="cpu")
ch = a.infer(b, p)
c = np.asarray(ch.centres)
d = np.linalg.norm(c[:, None, :] - p[None, :, :], axis=2)
nearest = d.min(axis=1)
print("path pts", len(p), "centres", len(c))
print("dist centre->nearest path point: min %.4f median %.4f max %.4f" % (nearest.min(), np.median(nearest), nearest.max()))
print("first path pts", np.round(p[:3], 3).tolist())
print("first centres", np.round(c[:3], 3).tolist())
print("last path pt", np.round(p[-1], 3).tolist(), "last centre", np.round(c[-1], 3).tolist())
