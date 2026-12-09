import sys, json
import os
os.makedirs("dipper/diagnostics_out", exist_ok=True)
sys.path.insert(0, "dipper/src")
import numpy as np
from dipper import load_policy, MapSpec, evaluate_path, plan, render_grid

spec = MapSpec(size=100, resolution=0.1, origin=(-5, -5))
policy = load_policy("dipper/models/model_logg_epoch_5_batch_71999.pth")

def img(grid):
    return np.repeat(np.asarray(grid, dtype=np.float32)[..., None], 3, axis=2)

empty = np.zeros((100, 100), dtype=np.float32)

wall = np.zeros((100, 100), dtype=np.float32)
wall[:, 50] = 100.0
wall[85:, 50] = 0.0

tunnel = np.zeros((100, 100), dtype=np.float32)
tunnel[:20, :] = 100.0
tunnel[60:, :] = 100.0

scenarios = {
    "empty": (empty, (-4.0, -4.0), (4.0, 4.0)),
    "wall_gap": (wall, (-4.0, 0.0), (4.0, 0.0)),
    "tunnel": (tunnel, (-4.5, 0.0), (4.5, 0.0)),
}
panels = []
for name, (grid, s, g) in scenarios.items():
    for seed in (0, 1):
        out = plan(policy, img(grid), np.array(s), np.array(g), spec=spec, seed=seed)
        m = evaluate_path(out.path, grid.astype(np.float32), spec)
        print(f"{name:9s} seed={seed} coll={m.collision_fraction:.3f} len={m.path_length_m:.2f}")
        panels.append((f"{name} s{seed} c={m.collision_fraction:.2f}", out.path))
    render_grid(img(grid)[..., 0], panels, spec, out_path=f"dipper/diagnostics_out/syn_{name}.png")