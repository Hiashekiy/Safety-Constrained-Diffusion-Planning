import sys, json
import os
os.makedirs("dipper/diagnostics_out", exist_ok=True)
sys.path.insert(0, "dipper/src")
import numpy as np
from dipper import load_policy, load_cost_map, load_map, plan, evaluate_path, MapSpec, DDPMSchedule

policy = load_policy("dipper/models/model_logg_epoch_5_batch_71999.pth")
spec = MapSpec()
cost = load_cost_map("dipper/assets/maze_occu_0.png")
img = load_map("dipper/assets/maze_occu_0.png")
ref = np.load("dipper/assets/maze_0_traj_1.npy").T

for pt in ("epsilon", "sample", "v_prediction"):
    sch = DDPMSchedule.squaredcos_cap_v2(prediction_type=pt)
    for seed in (0, 1):
        out = plan(policy, img, ref[0], ref[-1], spec=spec, seed=seed, schedule=sch)
        m = evaluate_path(out.path, cost, spec)
        print(pt, seed, json.dumps(m.as_dict()))