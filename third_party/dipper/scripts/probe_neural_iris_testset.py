import sys, numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS")
from src.neural_iris import infer_safe_region_batch_halfspaces
from src.neural_iris.geometry import extract_obstacle_boundary_points

path = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS\data\iris-dataset\splits\test_iris.npz"
d = np.load(path)
print("keys", list(d.keys()))
P0 = d["patches"][:3]
print("patches", d["patches"].shape, d["patches"].dtype, "uniq", np.unique(P0)[:10], "max", P0.max())
print("labels", d["labels"].shape, np.round(d["labels"][0], 3))

idx = np.arange(8)
pat = d["patches"][idx].astype(np.uint8)
A, b, Pm, c = infer_safe_region_batch_halfspaces(pat, patch_size=pat.shape[1])
for i in range(len(pat)):
    obs = extract_obstacle_boundary_points(pat[i] > 0)
    Ai = A[i]; bi = b[i]
    viol = 0 if Ai is None else int(np.any(obs @ Ai.T > bi + 1e-6, axis=1).sum())
    print("sample", i, "faces", None if Ai is None else len(Ai), "c", np.round(c[i], 1),
          "obs_pts", len(obs), "obs_inside_region", viol)
