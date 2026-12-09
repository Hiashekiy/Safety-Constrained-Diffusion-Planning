"""Print consecutive overlap failures for one sample_data npz."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_bridge_large as E  # noqa: E402

from ellipsenet.geometry.bridge import (  # noqa: E402
    BridgeConfig,
    bridge_disconnected_corridors,
    build_overlap_graph,
    compute_cumulative_arclength,
    convex_intersection_area,
    _order_regions_by_path,
)
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402


def main(stem: str) -> int:
    base = E.REPO_ROOT / "pathsafe_ellipse-3.0.0" / "ellipsenet" / "assets" / "sample_data" / "trajectories"
    fp = base / f"{stem}.npz"
    path_s = compute_cumulative_arclength(np.asarray(np.load(fp, allow_pickle=True)["path_xy"], dtype=np.float64))
    d = np.load(fp, allow_pickle=True)
    meta = json.loads(str(d["meta_json"]))
    res = round(float(meta["r_scene"]), 6)
    blocked = np.asarray(d["occupancy"] > 0.5, dtype=np.uint8)
    pts = np.asarray(d["path_xy"], dtype=np.float64)
    cfg = BridgeConfig()
    adapter = PSEAdapter(resolution_m=res, device="cpu")
    import torch
    from ellipsenet.geometry.polytopes import build_polytopes
    from ellipsenet.geometry.bridge import exact_region_collision_free, regions_from_polytopes

    chain = adapter.infer(blocked, pts)
    polys = build_polytopes(
        torch.as_tensor(chain.centres, dtype=torch.float32),
        torch.as_tensor(chain.a, dtype=torch.float32),
        torch.as_tensor(chain.b, dtype=torch.float32),
        torch.as_tensor(chain.theta, dtype=torch.float32),
        torch.as_tensor(blocked, dtype=torch.float32),
        float(res),
        region_margin_m=cfg.region_margin_m,
        max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m,
        refine=cfg.refine,
    )
    originals = regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
    for reg in originals:
        reg.collision_free = exact_region_collision_free(reg, blocked, res)
    br = bridge_disconnected_corridors(pts, originals, blocked, res, cfg, device="cpu")
    ordered = _order_regions_by_path(br.original_regions + br.bridge_regions)
    graph, areas = build_overlap_graph(ordered, cfg.intersection_area_eps)
    valid = [r for r in ordered if r.collision_free]
    print(f"{stem}: ordered={len(ordered)} valid={len(valid)} bridge={len(br.bridge_regions)}")
    for i in range(len(valid) - 1):
        a, b = valid[i], valid[i + 1]
        area = areas.get((a.polygon_id, b.polygon_id), 0.0)
        if area <= cfg.intersection_area_eps:
            sa = a.seed_point if a.seed_point is not None else np.full(2, np.nan)
            sb = b.seed_point if b.seed_point is not None else np.full(2, np.nan)
            print(f"  FAIL pair {a.polygon_id}(br={a.is_bridge}) -> {b.polygon_id}(br={b.is_bridge}) "
                  f"area={area:.6f} seeds {np.round(sa,2)} {np.round(sb,2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
