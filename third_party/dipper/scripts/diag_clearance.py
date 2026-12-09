"""Clearance of the sampled path to the occupancy grid, plus gap diagnostics."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ellipsenet.geometry.bridge import (  # noqa: E402
    BridgeConfig, bridge_disconnected_corridors, compute_cumulative_arclength,
    regions_from_polytopes,
)
from ellipsenet.geometry.polytopes import build_polytopes  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from maze_pilot.pse_adapter import PSEAdapter  # noqa: E402

from eval_bridge_large import pick_maze_samples  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.25
UP = 2


def load_blocked(p: Path) -> np.ndarray:
    b = (np.asarray(Image.open(p)) >= 50).astype(np.uint8)
    return np.repeat(np.repeat(b, UP, axis=0), UP, axis=1)


def to_stations(traj: np.ndarray, step_m: float = 1.0):
    pts = traj.T.astype(np.float64)
    pc = (pts[:, 0] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
    pr = (pts[:, 1] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
    pts_m = np.stack([pc * RES, pr * RES], axis=1)
    total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
    n = max(4, min(200, int(round(total / step_m)) + 1))
    return arc_length_resample(pts_m, n)


def main(n_samples: int, out: Path) -> None:
    samples = pick_maze_samples(DATA_DIR, n_samples=n_samples, seed=42)
    adapter = PSEAdapter(resolution_m=RES, device="cpu")
    cfg = BridgeConfig()
    rows = []
    t0 = time.perf_counter()
    for k, (mid, occ_p, traj_p) in enumerate(samples):
        blocked = load_blocked(occ_p)
        pts = to_stations(np.load(traj_p))
        path_s = compute_cumulative_arclength(pts)
        dist = distance_transform_edt(blocked == 0) * RES
        rc = np.clip(np.round(pts[:, 1] / RES).astype(int), 0, blocked.shape[0] - 1)
        cc = np.clip(np.round(pts[:, 0] / RES).astype(int), 0, blocked.shape[1] - 1)
        clr = dist[rc, cc]
        chain = adapter.infer(blocked, pts)
        polys = build_polytopes(
            torch.as_tensor(chain.centres, dtype=torch.float32),
            torch.as_tensor(chain.a, dtype=torch.float32),
            torch.as_tensor(chain.b, dtype=torch.float32),
            torch.as_tensor(chain.theta, dtype=torch.float32),
            torch.as_tensor(blocked, dtype=torch.float32), RES,
            region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
            window_margin_m=cfg.window_margin_m, refine=cfg.refine)
        orig = regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
        br = bridge_disconnected_corridors(pts, orig, blocked=blocked, resolution_m=RES, cfg=cfg, device="cpu")
        rep = br.report
        gaps = br.gaps_before
        gap_min_clr = []
        for g in gaps:
            m = (path_s >= g.gap_start_s - 1e-9) & (path_s <= g.gap_end_s + 1e-9)
            gap_min_clr.append(float(clr[m].min()) if m.any() else float("nan"))
        rows.append({
            "mid": mid,
            "n_stations": int(len(pts)),
            "blocked_stations": int((clr <= 0).sum()),
            "min_clearance": round(float(clr.min()), 4),
            "stations_lt_margin": int((clr < cfg.region_margin_m).sum()),
            "stations_lt_5cm": int((clr < 0.05).sum()),
            "gaps": len(gaps),
            "gap_min_clearance": [round(x, 4) for x in gap_min_clr],
            "uncovered_before": round(rep["uncovered_length_before"], 3),
            "uncovered_after": round(rep["uncovered_length_after"], 3),
            "connected": bool(rep["start_to_goal_connected"]),
            "ok": bool(rep["ok"]),
        })
        if (k + 1) % 25 == 0:
            print(f"  {k+1}/{len(samples)} {time.perf_counter()-t0:.0f}s", flush=True)

    gaps_all = [g for r in rows for g in r["gap_min_clearance"]]
    unc = np.array([r["uncovered_before"] for r in rows])
    print(f"\nsamples={len(rows)}  with_gap={int((unc>0).sum())}  sum_uncovered={unc.sum():.2f}")
    print("stations with clearance <= 0:", int(sum(r["blocked_stations"] for r in rows)),
          " < margin:", int(sum(r["stations_lt_margin"] for r in rows)),
          " < 5cm:", int(sum(r["stations_lt_5cm"] for r in rows)))
    print("samples whose min clearance < margin:", int(sum(1 for r in rows if r["min_clearance"] < cfg.region_margin_m)))
    print(f"gaps={len(gaps_all)}  gap_min_clearance<margin: {sum(1 for x in gaps_all if x < cfg.region_margin_m)}"
          f"  <2*margin: {sum(1 for x in gaps_all if x < 2*cfg.region_margin_m)}"
          f"  <5cm: {sum(1 for x in gaps_all if x < 0.05)}")
    print("connected:", int(sum(r["connected"] for r in rows)), "ok:", int(sum(r["ok"] for r in rows)))
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200,
         Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "demo" / "bridge_eval" / "diag_clearance.json")