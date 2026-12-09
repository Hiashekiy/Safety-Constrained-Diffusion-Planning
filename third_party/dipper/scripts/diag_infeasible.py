"""How much of the uncovered path is explained by stations inside blocked cells?"""
from __future__ import annotations

import json
import sys
import time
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
RES = 0.25
UP = 2


def load_blocked(p: Path) -> np.ndarray:
    b = (np.asarray(Image.open(p)) >= 50).astype(np.uint8)
    return np.repeat(np.repeat(b, UP, axis=0), UP, axis=1)


def to_stations(traj: np.ndarray, step_m: float = 1.0):
    pts = traj.T.astype(np.float64)
    px_col = (pts[:, 0] + 5.0) / 0.1
    px_row = (pts[:, 1] + 5.0) / 0.1
    px_col = px_col * UP + 0.5 * (UP - 1)
    px_row = px_row * UP + 0.5 * (UP - 1)
    pts_m = np.stack([px_col * RES, px_row * RES], axis=1)
    total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
    n = max(4, min(200, int(round(total / step_m)) + 1))
    return arc_length_resample(pts_m, n)


def blocked_stretches(blocked, pts, path_s):
    rc = np.round(pts[:, 1] / RES).astype(int)
    cc = np.round(pts[:, 0] / RES).astype(int)
    rc = np.clip(rc, 0, blocked.shape[0] - 1)
    cc = np.clip(cc, 0, blocked.shape[1] - 1)
    mask = blocked[rc, cc] > 0
    stretches = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            stretches.append((float(path_s[i]), float(path_s[j])))
            i = j + 1
        else:
            i += 1
    return mask, stretches


def overlap_len(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def main(n_samples: int, limit_out: Path) -> None:
    samples = pick_maze_samples(DATA_DIR, n_samples=n_samples, seed=42)
    adapter = PSEAdapter(resolution_m=RES, device="cpu")
    cfg = BridgeConfig()
    rows = []
    t_start = time.perf_counter()
    for k, (mid, occ_p, traj_p) in enumerate(samples):
        blocked = load_blocked(occ_p)
        traj = np.load(traj_p)
        pts_rs = to_stations(traj)
        path_s = compute_cumulative_arclength(pts_rs)
        mask, stretches = blocked_stretches(blocked, pts_rs, path_s)
        chain = adapter.infer(blocked, pts_rs)
        polys = build_polytopes(
            torch.as_tensor(chain.centres, dtype=torch.float32),
            torch.as_tensor(chain.a, dtype=torch.float32),
            torch.as_tensor(chain.b, dtype=torch.float32),
            torch.as_tensor(chain.theta, dtype=torch.float32),
            torch.as_tensor(blocked, dtype=torch.float32), RES,
            region_margin_m=cfg.region_margin_m, max_planes=cfg.max_planes,
            window_margin_m=cfg.window_margin_m, refine=cfg.refine)
        orig = regions_from_polytopes(polys, seed_points=pts_rs, path_s=path_s, is_bridge=False)
        br = bridge_disconnected_corridors(pts_rs, orig, blocked=blocked, resolution_m=RES, cfg=cfg, device="cpu")
        rep = br.report
        gaps = br.gaps_before
        unc_total = sum(g.gap_length for g in gaps)
        explained = 0.0
        for g in gaps:
            seg = (g.gap_start_s, g.gap_end_s)
            best = max((overlap_len(seg, st) for st in stretches), default=0.0)
            explained += min(best, g.gap_length)
        rows.append({
            "mid": mid,
            "n_stations": int(len(pts_rs)),
            "path_len": round(float(path_s[-1]), 3),
            "blocked_stations": int(mask.sum()),
            "blocked_stretches": len(stretches),
            "blocked_len": round(sum(b - a for a, b in stretches), 3),
            "gaps": len(gaps),
            "uncovered_len": round(unc_total, 3),
            "uncovered_explained": round(explained, 3),
            "start_blocked": bool(mask[0]),
            "goal_blocked": bool(mask[-1]),
            "gaps_after": rep["gap_count_after"],
            "uncovered_after": round(rep["uncovered_length_after"], 3),
            "connected": bool(rep["start_to_goal_connected"]),
            "ok": bool(rep["ok"]),
        })
        if (k + 1) % 10 == 0:
            print(f"  [{k+1}/{len(samples)}] {time.perf_counter()-t_start:.0f}s", flush=True)

    arr = np.array([r["uncovered_len"] for r in rows])
    expl = np.array([r["uncovered_explained"] for r in rows])
    with_gap = arr > 0
    print(f"\nsamples={len(rows)} with_uncovered={int(with_gap.sum())} "
          f"sum_uncovered={arr.sum():.2f} sum_explained={expl.sum():.2f} "
          f"ratio={expl.sum()/max(arr.sum(),1e-9):.3f}")
    print("samples with >=1 blocked station:", int(sum(1 for r in rows if r["blocked_stations"] > 0)))
    print("gaps fully explained by blocked stretches:",
          int(sum(1 for r in rows if r["uncovered_len"] > 0 and abs(r["uncovered_explained"] - r["uncovered_len"]) < 1e-6)),
          "of", int(with_gap.sum()))
    print("start_blocked:", int(sum(r["start_blocked"] for r in rows)),
          "goal_blocked:", int(sum(r["goal_blocked"] for r in rows)))
    print("connected(before-fix):", int(sum(r["connected"] for r in rows)), "ok:", int(sum(r["ok"] for r in rows)))
    limit_out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("wrote", limit_out)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60,
         Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "demo" / "bridge_eval" / "diag_infeasible.json")