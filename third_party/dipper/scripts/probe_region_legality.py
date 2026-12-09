import sys
import numpy as np
from matplotlib.path import Path as MplPath
sys.path.insert(0, r"D:\ProjectDirectory\Gauge_Diffusion_Convex_Polygon\dipper\scripts")
import viz_regions_native as V
from ellipsenet.geometry.bridge import BridgeConfig

cfg = BridgeConfig()
for mid in ["0", "4813"]:
    b, p = V.load(mid)
    ch, regs, merged, gaps, path_s = V.build(b, p, cfg)
    H, W = b.shape
    rr, cc = np.nonzero(b > 0)
    centres = np.stack([(cc + 0.5) * 0.1, (rr + 0.5) * 0.1], axis=1)
    bad = 0; free_false = 0; areas = []
    worst = None
    for r in regs:
        v = np.asarray(r.vertices)
        if v.shape[0] < 3:
            continue
        x, y = v[:, 0], v[:, 1]
        areas.append(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        inside = MplPath(v).contains_points(centres).sum()
        if not getattr(r, "collision_free", True):
            free_false += 1
        if inside > 0:
            bad += 1
            if worst is None or inside > worst[1]:
                worst = (r.polygon_id, int(inside), getattr(r, "collision_free", None), round(areas[-1], 2))
    print(f"maze_{mid}: regions={len(regs)} with_blocked_cells_inside={bad} collision_free_False={free_false} "
          f"area_median={np.median(areas):.2f} area_max={np.max(areas):.2f} worst={worst}")
