import sys, numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS")
from src.neural_iris import infer_safe_region_batch_halfspaces

tr = np.load(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS\data\iris-dataset\splits\train_iris.npz")
te = np.load(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS\data\iris-dataset\splits\test_iris.npz")
for name, d in [("train", tr), ("test", te)]:
    idx = np.arange(0, 6)
    pat = d["patches"][idx].astype(np.uint8)
    A, b, Pm, c = infer_safe_region_batch_halfspaces(pat, patch_size=128)
    print(name, "patch mean", pat.mean(), "obstacle frac", (pat > 0).mean().round(4))
    for i in range(len(pat)):
        evals, evecs = np.linalg.eigh(Pm[i])
        order = np.argsort(evals)
        ev = np.clip(evals[order], 1e-12, None)
        a = 1.0 / np.sqrt(ev[0]); bb = 1.0 / np.sqrt(ev[1])
        gt = d["labels"][idx[i]]
        print("  %d pred a=%.1f b=%.1f c=(%.1f,%.1f) | GT a=%.1f b=%.1f d=(%.1f,%.1f)" % (
            i, a, bb, c[i][0], c[i][1], gt[2], gt[3], gt[0] + 64.0, gt[1] + 64.0))
