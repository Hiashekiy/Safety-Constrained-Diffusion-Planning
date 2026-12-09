import sys
import os
os.makedirs("dipper/diagnostics_out", exist_ok=True)
sys.path.insert(0, "dipper/src")
import numpy as np
from dipper import load_policy, load_cost_map, load_map, MapSpec, evaluate_path, plan

spec = MapSpec()
MAP = os.environ.get("DIPPER_MAP", "dipper/assets/maze_0.png")
cost = load_cost_map(MAP)
img = load_map(MAP)
ref = np.load("dipper/assets/maze_0_traj_1.npy").T
policy = load_policy("dipper/models/model_logg_epoch_5_batch_71999.pth")

for end in (10, 30, 60, 120, 254):
    s, g = ref[0], ref[end]
    sep_m = float(np.linalg.norm(g - s))
    for seed in (0, 1):
        out = plan(policy, img, s, g, spec=spec, seed=seed)
        m = evaluate_path(out.path, cost, spec)
        print(f"end={end:3d} sep={sep_m:.2f}m seed={seed} coll={m.collision_fraction:.3f} len={m.path_length_m:.2f}")