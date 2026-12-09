
import sys, numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS")
import importlib
for m in ["torch","torchvision","shapely","matplotlib","scipy"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod,"__version__","?"))
    except Exception as e:
        print(m, "MISSING", type(e).__name__, e)
try:
    from src.neural_iris import infer_safe_region_halfspaces
    mask = np.zeros((128,128), np.uint8)
    mask[:, 60:64] = 255   # vertical wall
    A,b,P,c = infer_safe_region_halfspaces(mask, patch_size=128)
    print("ok faces", None if A is None else A.shape, "c", np.round(c,3))
    print("A", None if A is None else np.round(A,3).tolist())
    print("b", None if b is None else np.round(b,3).tolist())
except Exception as e:
    import traceback; traceback.print_exc()
