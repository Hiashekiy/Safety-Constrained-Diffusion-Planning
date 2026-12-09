"""Check arclength bookkeeping between stations and dense resampling on a few gaps."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ellipsenet.geometry.bridge import compute_cumulative_arclength  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402
from eval_bridge_large import pick_maze_samples  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES, UP = 0.25, 2

rows = {r["mid"]: r for r in json.loads((ROOT / "demo" / "bridge_eval" / "diag_dense_clearance.json").read_text(encoding="utf-8"))}
samples = {mid: (occ, traj) for mid, occ, traj in pick_maze_samples(DATA_DIR, n_samples=200, seed=42)}
for mid in ("369", "5399", "4813", "3372"):
    occ_p, traj_p = samples[mid]
    pts = np.load(traj_p).T.astype(np.float64)
    cell = RES / UP
    pc = (pts[:, 0] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
    pr = (pts[:, 1] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
    pts_m = np.stack([pc * cell, pr * cell], axis=1)
    raw_len = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
    n = max(4, min(200, int(round(raw_len / 1.0)) + 1))
    st = arc_length_resample(pts_m, n)
    st_img_len = float(np.linalg.norm(np.diff(st, axis=0), axis=1).sum())
    path_s = compute_cumulative_arclength(st)
    dense = arc_length_resample(st, max(4, int(round(raw_len / 0.02)) + 1))
    ds = compute_cumulative_arclength(dense)
    print(f"{mid}: raw_len={raw_len:.3f} st_len={st_img_len:.3f} path_s[-1]={path_s[-1]:.3f} dense_len={ds[-1]:.3f} dense_pts={len(dense)}")
    for g in rows[mid]["gaps"]:
        print(f"    gap [{g['start_s']}, {g['end_s']}]  inside_dense_len={g['end_s'] <= ds[-1]}")