import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from safety_diffusion.data import MazeDataset
from safety_diffusion.geometry import vertices_from_halfspaces
from safety_diffusion.sampling import make_iris_adapter
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box

dataset = MazeDataset()
blocked, traj_m, pair = dataset.sample(0, 0)
adapter = make_iris_adapter(crop_m=2.0, patch_size=128)
seq, _ = regions_from_guide(traj_m, blocked, adapter, stations=90, on_invalid="copy_previous")
A, bias, centre, mask = regions_to_unit_box(seq)
print("A", A.shape, "bias", bias.shape, "mask", mask.shape, mask.dtype)
print("mask true per region min/max", int(mask.sum(1).min()), int(mask.sum(1).max()))
print("mask first region", mask[0].astype(int).tolist()[:12])
print("A first region rows", np.round(A[0][:3], 3).tolist())
print("bias first", np.round(bias[0][:6], 4).tolist())
for i in [0, 2, 4]:
    keep = mask[i]
    try:
        v = vertices_from_halfspaces(A[i][keep], bias[i][keep])
        print(i, "vertices", v.shape)
    except Exception as exc:
        print(i, "failed", type(exc).__name__, exc)