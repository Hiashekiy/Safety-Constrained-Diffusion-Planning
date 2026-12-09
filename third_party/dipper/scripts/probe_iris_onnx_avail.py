import sys, json, importlib
import numpy as np
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS")
for m in ["onnxruntime","onnx"]:
    try:
        mod = importlib.import_module(m); print(m, getattr(mod,"__version__","?"))
    except Exception as e:
        print(m, "MISSING", e)
print("--- metrics json")
print(open(r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\Neural-IRIS\logs\neural_iris_eval\readme_verify\test_metrics.json").read()[:800])
