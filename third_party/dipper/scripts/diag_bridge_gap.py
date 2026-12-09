"""Focused diagnosis: gap spans, seed placement, failing links."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import ellipsenet.geometry.bridge as B  # noqa: E402
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"

_orig_sample = B._sample_gap_seeds
_orig_refine = B._refine_chain_connections


def load_sample(mid: str, station_step_m: float = 1.0):
    occ = DATA_DIR / f"maze_occu_{mid}.png"
    trajs = sorted(DATA_DIR.glob(f"maze_{mid}_traj_*.npy"))
    im = np.asarray(Image.open(occ))
    blocked = (im >= 50).astype(np.uint8)
    blocked = np.repeat(np.repeat(blocked, 2, axis=0), 2, axis=1)
    traj = np.load(trajs[0]).T.astype(np.float64)
    px_col = (traj[:, 0] + 5.0) / 0.1 * 2 + 0.5
    px_row = (traj[:, 1] + 5.0) / 0.1 * 2 + 0.5
    pts_m = np.stack([px_col * 0.25, px_row * 0.25], axis=1)
    total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
    n = max(4, min(200, int(round(total / station_step_m)) + 1))
    return blocked, arc_length_resample(pts_m, n)


def main(mid: str) -> None:
    blocked, pts_rs = load_sample(mid)
    cfg = B.BridgeConfig()
    adapter = PSEAdapter(resolution_m=0.25, device="cpu")
    chain = adapter.infer(blocked, pts_rs)
    polys = build_polytopes(
        torch.as_tensor(chain.centres, dtype=torch.float32),
        torch.as_tensor(chain.a, dtype=torch.float32),
        torch.as_tensor(chain.b, dtype=torch.float32),
        torch.as_tensor(chain.theta, dtype=torch.float32),
        torch.as_tensor(blocked, dtype=torch.float32),
        0.25, region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
        window_margin_m=cfg.window_margin_m, refine=cfg.refine,
    )
    path_s = B.compute_cumulative_arclength(pts_rs)
    orig = B.regions_from_polytopes(polys, seed_points=pts_rs, path_s=path_s, is_bridge=False)

    log = []

    def sample_gap_seeds(*a, **k):
        out = _orig_sample(*a, **k)
        log.append(("sample", [round(float(x), 3) for x in np.asarray(out[0]).ravel()]))
        return out

    def refine(*a, **k):
        out = _orig_refine(*a, **k)
        log.append(("refine_ok", out if not isinstance(out, tuple) else str(out)[:200]))
        return out

    B._sample_gap_seeds = sample_gap_seeds
    B._refine_chain_connections = refine
    try:
        res = B.bridge_disconnected_corridors(pts_rs, orig, blocked=blocked, resolution_m=0.25, cfg=cfg, device="cpu")
    finally:
        B._sample_gap_seeds = _orig_sample
        B._refine_chain_connections = _orig_refine

    print("gaps_before:", len(res.gaps_before), "gaps_after:", len(res.gaps_after),
          "uncovered_before:", round(res.report["uncovered_length_before"], 3),
          "uncovered_after:", round(res.report["uncovered_length_after"], 3))

    for g in res.gaps_before:
        print(f"GAP {g.gap_id} {g.kind} span=({g.gap_start_s:.3f},{g.gap_end_s:.3f}) len={g.gap_length:.3f} "
              f"left={g.left_polygon_ids} right={g.right_polygon_ids}")

    print("--- seed batches requested (s values) ---")
    for kind, val in log:
        if kind == "sample":
            print("  seeds:", val)
        else:
            print("  refine:", val)

    print("--- bridge regions ---")
    for r in res.bridge_regions:
        slack = float((r.b - r.A @ r.seed_point).min()) if r.seed_point is not None else float("nan")
        print(f"  {r.polygon_id} s={r.seed_path_s:.3f} area={r.area:.4f} planes={r.A.shape[0]} "
              f"cf={r.collision_free} slack={slack:+.4f} ivs={[(round(a,3), round(b,3)) for a, b in r.covered_intervals]}")

    print("--- failing links ---")
    for r in res.bridge_regions:
        for other in orig:
            area, _ = B.convex_intersection_area(r, other)
            if area <= cfg.intersection_area_eps:
                pass
    ordered = res.ordered_regions
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        area, _ = B.convex_intersection_area(a, b)
        if area <= cfg.intersection_area_eps:
            print(f"  FAIL {a.polygon_id}{'B' if a.is_bridge else ''}(s={a.seed_path_s}) -> "
                  f"{b.polygon_id}{'B' if b.is_bridge else ''}(s={b.seed_path_s}) area={area:.5f}")
            print(f"       a_ivs={[(round(x,3), round(y,3)) for x, y in a.covered_intervals]}")
            print(f"       b_ivs={[(round(x,3), round(y,3)) for x, y in b.covered_intervals]}")
            print(f"       a_planes={a.A.shape[0]} b_planes={b.A.shape[0]} a_area={a.area:.3f} b_area={b.area:.3f}")

    print("--- original regions with empty coverage ---")
    empty = [r for r in orig if not r.covered_intervals]
    print("  count:", len(empty), "ids:", [r.polygon_id for r in empty][:20])
    print("--- original region coverage table (id, seed_s, ivs) ---")
    for r in orig[:12]:
        print(f"  {r.polygon_id} s={r.seed_path_s:.3f} ivs={[(round(x,3), round(y,3)) for x, y in r.covered_intervals]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "4813")
