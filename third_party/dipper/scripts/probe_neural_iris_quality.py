"""Sanity check of the vendored model on its own test split, plus metrics file."""
import sys, json
import numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS")
from src.neural_iris import infer_safe_region_batch_halfspaces
from src.neural_iris.geometry import extract_obstacle_boundary_points

d = np.load(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS\data\iris-dataset\splits\test_iris.npz")
idx = np.arange(0, 400, 20)
pat = d["patches"][idx].astype(np.uint8)
lab = d["labels"][idx]
A, b, Pm, c = infer_safe_region_batch_halfspaces(pat, patch_size=128)
pred_ab = []
for i in range(len(pat)):
    evals, evecs = np.linalg.eigh(Pm[i])
    order = np.argsort(evals)
    evals = np.clip(evals[order], 1e-12, None)
    pred_ab.append((1.0 / np.sqrt(evals[0]), 1.0 / np.sqrt(evals[1])))
pred_ab = np.array(pred_ab)
print("GT   a,b  mean", np.round(lab[:, 2:4].mean(axis=0), 1), " median", np.round(np.median(lab[:, 2:4], axis=0), 1))
print("PRED a,b  mean", np.round(pred_ab.mean(axis=0), 1), " median", np.round(np.median(pred_ab, axis=0), 1))
print("GT centre offset (dx,dy) mean", np.round(lab[:, 0:2].mean(axis=0), 1), "pred", np.round((c - 64.0).mean(axis=0), 1))
viol = []
for i in range(len(pat)):
    obs = extract_obstacle_boundary_points(pat[i] > 0)
    inside = int(np.all(obs @ A[i].T <= b[i] + 1e-6, axis=1).sum())
    viol.append((len(A[i]), len(obs), inside))
print("faces/obs/inside first 8", viol[:8])
print("mean inside", np.mean([v[2] for v in viol]))
try:
    m = json.load(open(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS\logs\neural_iris_eval\readme_verify\test_metrics.json"))
    print("metrics", json.dumps(m)[:600])
except Exception as e:
    print("metrics read failed", e)
