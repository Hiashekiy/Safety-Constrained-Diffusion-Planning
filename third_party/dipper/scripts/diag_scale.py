"""Print station count, path length and gap spans inside a single bridge call."""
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
RES, UP = 0.25, 2
mid_target = sys.argv[1] if len(sys.argv) > 1 else "369"
samples = {m: (o, t) for m, o, t in pick_maze_samples(DATA_DIR, n_samples=200, seed=42)}
occ_p, traj_p = samples[mid_target]

b = (np.asarray(Image.open(occ_p)) >= 50).astype(np.uint8)
blocked = np.repeat(np.repeat(b, UP, axis=0), UP, axis=1)
traj = np.load(traj_p)
print("traj shape", traj.shape)
raw = traj.T.astype(np.float64)
cell = RES / UP
pc = (raw[:, 0] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
pr = (raw[:, 1] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
pts_m = np.stack([pc * cell, pr * cell], axis=1)
total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
n = max(4, min(200, int(round(total / 1.0)) + 1))
pts = arc_length_resample(pts_m, n)
path_s = compute_cumulative_arclength(pts)
print(f"n={n} stations_len={path_s[-1]:.3f} first={pts[0]} last={pts[-1]}")

adapter = PSEAdapter(resolution_m=RES, device="cpu")
chain = adapter.infer(blocked, pts)
print("chain", None if chain is None else (chain.centres.shape, str(chain.centres[:1]), str(chain.centres[-1])))
polys = build_polytopes(
    torch.as_tensor(chain.centres, dtype=torch.float32),
    torch.as_tensor(chain.a, dtype=torch.float32),
    torch.as_tensor(chain.b, dtype=torch.float32),
    torch.as_tensor(chain.theta, dtype=torch.float32),
    torch.as_tensor(blocked, dtype=torch.float32), RES,
    region_margin_m=0.02, max_planes=16, window_margin_m=3.0, refine=True)
orig = regions_from_polytopes(polys, seed_points=pts, path_s=path_s, is_bridge=False)
ends = [max((iv[1] for iv in r.covered_intervals), default=-1.0) for r in orig]
print("max covered end:", round(max(ends), 3))
br = bridge_disconnected_corridors(pts, orig, blocked=blocked, resolution_m=RES, cfg=BridgeConfig(), device="cpu")
print("gaps_before:", [(round(g.gap_start_s, 3), round(g.gap_end_s, 3), g.kind) for g in br.gaps_before])
print("report uncovered before/after:", br.report["uncovered_length_before"], br.report["uncovered_length_after"])