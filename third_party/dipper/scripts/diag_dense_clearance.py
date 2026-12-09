"""Per-gap minimum clearance measured on a dense (2 cm) resampling of the path."""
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
DENSE_STEP = 0.02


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


def clearance_at(pts: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rc = np.clip(np.round(pts[:, 1] / RES).astype(int), 0, dist.shape[0] - 1)
    cc = np.clip(np.round(pts[:, 0] / RES).astype(int), 0, dist.shape[1] - 1)
    return dist[rc, cc]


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
        dense = arc_length_resample(pts, max(4, int(round(path_s[-1] / DENSE_STEP)) + 1))
        dense_s = compute_cumulative_arclength(dense)
        dclr = clearance_at(dense, dist)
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
        gaps = []
        for g in br.gaps_before:
            m = (dense_s >= g.gap_start_s - 1e-9) & (dense_s <= g.gap_end_s + 1e-9)
            gaps.append({
                "start_s": round(g.gap_start_s, 3),
                "end_s": round(g.gap_end_s, 3),
                "len": round(g.gap_end_s - g.gap_start_s, 3),
                "min_clearance": round(float(dclr[m].min()), 4) if m.any() else None,
            })
        rows.append({
            "mid": mid,
            "dense_min_clearance": round(float(dclr.min()), 4),
            "dense_blocked_points": int((dclr <= 0).sum()),
            "gaps": gaps,
            "uncovered_before": round(rep["uncovered_length_before"], 3),
            "uncovered_after": round(rep["uncovered_length_after"], 3),
            "connected": bool(rep["start_to_goal_connected"]),
            "ok": bool(rep["ok"]),
        })
        if (k + 1) % 50 == 0:
            print(f"  {k+1}/{len(samples)} {time.perf_counter()-t0:.0f}s", flush=True)

    allg = [g for r in rows for g in r["gaps"]]
    margin = cfg.region_margin_m
    print(f"\nsamples={len(rows)} with_gap={sum(1 for r in rows if r['gaps'])} sum_uncovered={sum(r['uncovered_before'] for r in rows):.2f}")
    print("dense blocked points:", int(sum(r["dense_blocked_points"] for r in rows)),
          " samples with any blocked point:", int(sum(1 for r in rows if r["dense_blocked_points"])))
    print("samples dense_min_clearance < margin:", int(sum(1 for r in rows if r["dense_min_clearance"] < margin)),
          " < 1cm:", int(sum(1 for r in rows if r["dense_min_clearance"] < 0.01)))
    print(f"gaps={len(allg)}  gap_min_clearance<margin: {sum(1 for g in allg if g['min_clearance'] is not None and g['min_clearance'] < margin)}"
          f"  <1cm: {sum(1 for g in allg if g['min_clearance'] is not None and g['min_clearance'] < 0.01)}")
    print("connected:", sum(r["connected"] for r in rows), "ok:", sum(r["ok"] for r in rows))
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200,
         Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "demo" / "bridge_eval" / "diag_dense_clearance.json")