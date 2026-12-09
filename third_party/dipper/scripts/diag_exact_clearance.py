"""Exact-ish (1 cm grid) clearance along the path, evaluated on the saved gap spans."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, zoom

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from maze_pilot.coords import arc_length_resample  # noqa: E402
from eval_bridge_large import pick_maze_samples  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.25
UP = 2
FINE = 0.01


def main(json_path: Path) -> None:
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    wanted = {r["mid"]: r for r in rows if r["gaps"]}
    samples = {mid: (occ, traj) for mid, occ, traj in pick_maze_samples(DATA_DIR, n_samples=200, seed=42)}
    margin = 0.02
    per_gap = []
    for mid, r in wanted.items():
        occ_p, traj_p = samples[mid]
        b = (np.asarray(Image.open(occ_p)) >= 50).astype(np.uint8)
        cell = RES / UP
        factor = int(round(cell / FINE))
        fine = np.repeat(np.repeat(b, factor, axis=0), factor, axis=1)
        dist = distance_transform_edt(fine == 0) * FINE
        pts = np.load(traj_p).T.astype(np.float64)
        pc = (pts[:, 0] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
        pr = (pts[:, 1] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
        pts_m = np.stack([pc * cell, pr * cell], axis=1)
        total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
        n = max(4, min(200, int(round(total / 1.0)) + 1))
        st = arc_length_resample(pts_m, n)
        dense = arc_length_resample(st, max(4, int(round(total / 0.02)) + 1))
        ds = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
        rc = np.clip(np.round(dense[:, 1] / FINE).astype(int), 0, dist.shape[0] - 1)
        cc = np.clip(np.round(dense[:, 0] / FINE).astype(int), 0, dist.shape[1] - 1)
        clr = dist[rc, cc]
        for g in r["gaps"]:
            m = (ds >= g["start_s"] - 1e-9) & (ds <= g["end_s"] + 1e-9)
            sub = clr[m] if m.any() else np.array([np.nan])
            per_gap.append({
                "mid": mid, "span": [g["start_s"], g["end_s"]], "len": g["len"],
                "min_clearance": round(float(np.nanmin(sub)), 4),
                "n_points": int(m.sum()),
            })
        print(f"{mid}: path_min_clearance={clr.min():.4f}", flush=True)

    per_gap.sort(key=lambda x: x["min_clearance"])
    print("\nper-gap clearance (1 cm grid):")
    for g in per_gap:
        print(f"  {g['mid']}  span=[{g['span'][0]}, {g['span'][1]}] len={g['len']}  min_clr={g['min_clearance']}")
    n = len(per_gap)
    print(f"\ngaps={n}  <margin({margin}): {sum(1 for g in per_gap if g['min_clearance'] < margin)}"
          f"  in (0,margin): {sum(1 for g in per_gap if 0 < g['min_clearance'] < margin)}"
          f"  <=0: {sum(1 for g in per_gap if g['min_clearance'] <= 0)}"
          f"  >=5cm: {sum(1 for g in per_gap if g['min_clearance'] >= 0.05)}")
    out = ROOT / "demo" / "bridge_eval" / "diag_exact_clearance.json"
    out.write_text(json.dumps(per_gap, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo" / "bridge_eval" / "diag_dense_clearance.json")