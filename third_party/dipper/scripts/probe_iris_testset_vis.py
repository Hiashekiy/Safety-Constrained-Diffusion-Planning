"""Visual check: patch + predicted ellipse/region + GT label ellipse on IRIS test samples."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS")
from src.neural_iris import infer_safe_region_halfspaces
from src.neural_iris.geometry import get_ellipse_points

d = np.load(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS\data\iris-dataset\splits\test_iris.npz")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for j, i in enumerate([0, 5, 9]):
    patch = d["patches"][i]
    lab = d["labels"][i]
    A, b, Pm, c = infer_safe_region_halfspaces(patch, patch_size=128)
    ax = axes[j]
    ax.imshow(patch, cmap="Greys", origin="lower")
    gt_c = np.array([64.0 + lab[0], 64.0 + lab[1]])
    gt_P = np.array([[lab[5], -lab[4]], [lab[4], lab[5]]]) @ np.diag([lab[2], lab[3]]) @ np.array([[lab[5], -lab[4]], [lab[4], lab[5]]]).T
    gt = get_ellipse_points(gt_P, gt_c)
    ax.plot(gt[:, 0], gt[:, 1], "b--", lw=2, label="GT label ellipse")
    pr = get_ellipse_points(Pm, c)
    ax.plot(pr[:, 0], pr[:, 1], "r-", lw=2, label="pred ellipse")
    ax.plot(c[0], c[1], "r+", ms=12)
    ax.set_title("test %d  pred axes=%s GT a,b=(%.1f,%.1f)" % (i, np.round(np.linalg.eigvalsh(Pm), 3), lab[2], lab[3]))
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(0, 128); ax.set_ylim(0, 128)
out = r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\demo\bridge_viz\neural_iris_testset_check.png"
fig.tight_layout(); fig.savefig(out, dpi=110); print("saved", out)
