"""Per-gap clearance at 1 cm resolution, using the same world scale as eval_bridge_large."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from maze_pilot.coords import arc_length_resample  # noqa: E402
from eval_bridge_large import pick_maze_samples  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES, UP = 0.25, 2
FINE = 0.01


def main(json_path: Path) -> None:
    rows = json.loads(json_path.read_text(encoding="utf-8"))
    wanted = {r["mid"]: r for r in rows if r["gaps"]}
    samples = {m: (o, t) for m, o, t in pick_maze_samples(DATA_DIR, n_samples=200, seed=42)}
    factor = int(round(RES / FINE))
    per_gap = []
    for mid, r in wanted.items():
        occ_p, traj_p = samples[mid]
        b = (np.asarray(Image.open(occ_p)) >= 50).astype(np.uint8)
        block_up = np.repeat(np.repeat(b, UP, axis=0), UP, axis=1)
        fine = np.repeat(np.repeat(block_up, factor, axis=0), factor, axis=1)
        dist = distance_transform_edt(fine == 0) * FINE

        traj = np.load(traj_p).T.astype(np.float64)
        px_col = (traj[:, 0] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
        px_row = (traj[:, 1] + 5.0) / 0.1 * UP + 0.5 * (UP - 1)
        pts_m = np.stack([px_col * RES, px_row * RES], axis=1)
        total = float(np.linalg.norm(np.diff(pts_m, axis=0), axis=1).sum())
        st = arc_length_resample(pts_m, max(4, min(200, int(round(total / 1.0)) + 1)))
        dense = arc_length_resample(st, max(4, int(round(total / 0.02)) + 1))
        ds = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
        rc = np.clip(np.round(dense[:, 1] / FINE).astype(int), 0, dist.shape[0] - 1)
        cc = np.clip(np.round(dense[:, 0] / FINE).astype(int), 0, dist.shape[1] - 1)
        clr = dist[rc, cc]
        for g in r["gaps"]:
            m = (ds >= g["start_s"] - 1e-9) & (ds <= g["end_s"] + 1e-9)
            per_gap.append({
                "mid": mid, "span": [g["start_s"], g["end_s"]], "len": g["len"],
                "min_clearance": round(float(clr[m].min()), 4) if m.any() else None,
                "n": int(m.sum()), "dense_len": round(float(ds[-1]), 2),
            })

    nogo = [g for g in per_gap if g["min_clearance"] is None]
    ok = [g for g in per_gap if g["min_clearance"] is not None]
    ok.sort(key=lambda x: x["min_clearance"])
    print("gaps with no sample in span (scale mismatch):", len(nogo))
    for g in ok:
        print(f"  {g['mid']}  span=[{g['span'][0]}, {g['span'][1]}] len={g['len']}  min_clr={g['min_clearance']}")
    margin = 0.02
    print(f"\ngaps={len(ok)}  <=0 (through blocked cell): {sum(1 for g in ok if g['min_clearance'] <= 0)}"
          f"  in (0,{margin}): {sum(1 for g in ok if 0 < g['min_clearance'] < margin)}"
          f"  >=5cm: {sum(1 for g in ok if g['min_clearance'] >= 0.05)}")
    out = ROOT / "demo" / "bridge_eval" / "diag_gap_clearance.json"
    out.write_text(json.dumps(per_gap, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo" / "bridge_eval" / "diag_dense_clearance.json")