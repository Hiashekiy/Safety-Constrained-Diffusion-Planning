import sys
import os
os.makedirs("dipper/diagnostics_out", exist_ok=True)
sys.path.insert(0, "dipper/src")
import numpy as np
from dipper import load_policy, load_cost_map, MapSpec, evaluate_path, plan

spec = MapSpec()
cost = load_cost_map("dipper/assets/maze_occu_0.png")
ref = np.load("dipper/assets/maze_0_traj_1.npy").T
policy = load_policy("dipper/models/model_logg_epoch_5_batch_71999.pth")

def img(grid):
    return np.repeat(np.asarray(grid, dtype=np.float32)[..., None], 3, axis=2)

for T in (0.5, 5.0, 25.0, 50.0):
    binar = np.where(cost >= T, 100.0, 0.0)
    for seed in (0, 1):
        out = plan(policy, img(binar), ref[0], ref[-1], spec=spec, seed=seed)
        m = evaluate_path(out.path, cost, spec)
        d = np.linalg.norm(out.path[:, None, :] - ref[None, :, :], axis=2).min(axis=1).mean()
        print(f"T={T:5.1f} seed={seed} coll={m.collision_fraction:.3f} len={m.path_length_m:.2f} dist={d:.3f} free_frac={float((binar<50).mean()):.3f}")