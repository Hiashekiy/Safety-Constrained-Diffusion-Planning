"""Coverage and region count for a set of station polygon scales."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import eval_bridge_large as E
from traj_map import MapResolver
from maze_pilot.pse_adapter import PSEAdapter
from maze_pilot.stations import select_stations
from ellipsenet.geometry.bridge import (
    BridgeConfig, _attach_coverage, compute_cumulative_arclength,
    regions_from_polytopes, convex_intersection_area,
)
from ellipsenet.geometry.polytopes import build_polytopes

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.1
cfg = BridgeConfig(region_radius_m=2.0)
SCALES = [0.5, 0.4, 0.35, 0.3]
adapter = PSEAdapter(resolution_m=RES, device="cpu")
resolver = MapResolver(DATA, window=3)

for mid in ["0", "4813", "9776", "3372"]:
    m, *_ = resolver.resolve(int(mid), 0)
    blocked = resolver.blocked(m)
    t = resolver.traj(int(mid), 0)
    full = np.stack([t[:, 0] + 5.0, t[:, 1] + 5.0], axis=1)
    full_s = compute_cumulative_arclength(full)
    for scale in SCALES:
        sel = select_stations(full, blocked, RES, polygon_scale=scale)
        st = full[sel]
        ch = adapter.infer(blocked, st)
        polys = build_polytopes(
            torch.as_tensor(ch.centres, dtype=torch.float32),
            torch.as_tensor(ch.a, dtype=torch.float32),
            torch.as_tensor(ch.b, dtype=torch.float32),
            torch.as_tensor(ch.theta, dtype=torch.float32),
            torch.as_tensor(blocked, dtype=torch.float32), RES,
            region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
            window_margin_m=cfg.window_margin_m, radius_cap_m=cfg.region_radius_m,
            refine=cfg.refine)
        st_s = compute_cumulative_arclength(st)
        regs = regions_from_polytopes(polys, seed_points=st, path_s=st_s, is_bridge=False)
        _, merged, gaps = _attach_coverage(regs, full, full_s, cfg)
        unc = float(sum(g.gap_length for g in gaps))
        ok = [r for r in regs if getattr(r, "collision_free", True)]
        areas = [convex_intersection_area(ok[i], ok[i + 1])[0] for i in range(len(ok) - 1)]
        areas = np.asarray(areas) if areas else np.zeros(1)
        gaps_m = np.diff(full_s[sel])
        print(f"maze_{mid:>4} scale={scale:.2f} stations={sel.size:>3} med_gap={np.median(gaps_m):.2f} "
              f"regions={len(regs):>3} cover={(1 - unc / full_s[-1]) * 100:6.2f}% uncov={unc:.2f}m "
              f"zero_pairs={int((areas <= cfg.intersection_area_eps).sum())} min_area={areas.min():.3f}")
