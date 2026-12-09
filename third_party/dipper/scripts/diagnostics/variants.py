import sys, json
import os
os.makedirs("dipper/diagnostics_out", exist_ok=True)
sys.path.insert(0, "dipper/src")
import numpy as np
from dipper import load_policy, load_cost_map, MapSpec, evaluate_path, plan, detect_encoding

spec = MapSpec()
cost = load_cost_map("dipper/assets/maze_occu_0.png")
ref = np.load("dipper/assets/maze_0_traj_1.npy").T
vals, counts = np.unique(cost.astype(np.uint8), return_counts=True)
print("unique_value:count", list(zip(vals.tolist(), counts.tolist()))[:20])
print("n_unique", len(vals))

def to_img(grid):
    return np.repeat(grid[..., None], 3, axis=2).astype(np.float32)

policy = load_policy("dipper/models/model_logg_epoch_5_batch_71999.pth")
base = cost.copy()
variants = {
    "as_is": to_img(base),
    "flip_polarity": to_img(100.0 - base),
    "flipud": to_img(np.flipud(base)),
    "fliplr": to_img(np.fliplr(base)),
    "transpose": to_img(base.T.copy()),
    "binary_wall1": to_img((base >= 50).astype(np.float32) * 100.0),
}
for name, img in variants.items():
    for seed in (0, 1):
        out = plan(policy, img, ref[0], ref[-1], spec=spec, seed=seed)
        m = evaluate_path(out.path, cost, spec)
        d = np.linalg.norm(out.path[:, None, :] - ref[None, :, :], axis=2).min(axis=1).mean()
        print(f"{name:14s} seed={seed} coll={m.collision_fraction:.3f} len={m.path_length_m:.2f} meanDistToRef={d:.3f}")