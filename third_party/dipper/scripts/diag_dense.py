"""Is the wall crossing an artifact of 1 m resampling or present in the dense path?"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"
RES = 0.25


def main(mid: str) -> None:
    occ = DATA_DIR / f"maze_occu_{mid}.png"
    raw = (np.asarray(Image.open(occ)) >= 50).astype(np.uint8)
    blocked = np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1)
    traj_px = np.load(sorted(DATA_DIR.glob(f"maze_{mid}_traj_*.npy"))[0]).T.astype(np.float64)
    print("traj raw shape", traj_px.shape, "x range", traj_px[:, 0].min(), traj_px[:, 0].max(),
          "y range", traj_px[:, 1].min(), traj_px[:, 1].max())

    px_col = (traj_px[:, 0] + 5.0) / 0.1 * 2 + 0.5
    px_row = (traj_px[:, 1] + 5.0) / 0.1 * 2 + 0.5
    dense = np.stack([px_col * RES, px_row * RES], axis=1)
    print("dense m range x", round(dense[:, 0].min(), 2), round(dense[:, 0].max(), 2),
          "y", round(dense[:, 1].min(), 2), round(dense[:, 1].max(), 2))
    print("grid extent m", blocked.shape[1] * RES, blocked.shape[0] * RES)

    rc = np.round(dense[:, 1] / RES).astype(int)
    cc = np.round(dense[:, 0] / RES).astype(int)
    out = (rc < 0) | (rc >= blocked.shape[0]) | (cc < 0) | (cc >= blocked.shape[1])
    hits = blocked[np.clip(rc, 0, blocked.shape[0] - 1), np.clip(cc, 0, blocked.shape[1] - 1)] > 0
    print("dense stats:", len(dense), "out_of_map", int(out.sum()), "blocked_hits", int((hits & ~out).sum()),
          "frac", round(float((hits & ~out).mean()), 4))

    seg = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    print("dense step stats: min", round(float(seg.min()), 4), "median", round(float(np.median(seg)), 3),
          "max", round(float(seg.max()), 3), "total_len", round(float(seg.sum()), 2))

    idx = np.where(hits & ~out)[0]
    if idx.size:
        print("first blocked dense samples:", [(int(i), round(float(dense[i, 0]), 2), round(float(dense[i, 1]), 2)) for i in idx[:10]])
        i0 = int(idx[0])
        lo, hi = max(0, i0 - 6), min(len(dense), i0 + 7)
        for i in range(lo, hi):
            r, c = int(rc[i]), int(cc[i])
            print(f"  i={i} pt=({dense[i,0]:.2f},{dense[i,1]:.2f}) cell=({r},{c}) blk={blocked[r,c]}")

    # where does the path cross row 110/111 (the wall)?
    for row in (110, 111):
        ymid = (row + 0.5) * RES
        band = np.where(np.abs(dense[:, 1] - ymid) < 0.06)[0]
        if band.size:
            xs = np.unique(np.round(dense[band, 0], 2))
            print(f"row {row} (y~{ymid:.2f}): path x values {xs[:20]} count={band.size}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "4813")