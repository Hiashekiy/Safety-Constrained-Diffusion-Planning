"""Wide raw-grid view with the path overlaid, to see whether a doorway exists."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"


def main(mid: str, cx: float, cy: float, half_c: int, half_r: int, res: float = 0.25) -> None:
    raw = (np.asarray(Image.open(DATA_DIR / f"maze_occu_{mid}.png")) >= 50).astype(np.uint8)
    traj = np.load(sorted(DATA_DIR.glob(f"maze_{mid}_traj_*.npy"))[0]).T.astype(np.float64)
    px_col = (traj[:, 0] + 5.0) / 0.1 * 2 + 0.5
    px_row = (traj[:, 1] + 5.0) / 0.1 * 2 + 0.5
    pts_m = np.stack([px_col * res, px_row * res], axis=1)
    rc = np.round(pts_m[:, 1] / res).astype(int)
    cc = np.round(pts_m[:, 0] / res).astype(int)
    raw_r = (rc // 2)
    raw_c = (cc // 2)
    occupied = set(zip(raw_r.tolist(), raw_c.tolist()))

    centre_r, centre_c = int(round(cy / res)) // 2, int(round(cx / res)) // 2
    print(f"raw centre ({centre_r},{centre_c});  # = wall, . = free, * = path cell, rows/cols labelled")
    header = "       " + "".join(str((centre_c + i) % 10) for i in range(-half_c, half_c + 1))
    print(header)
    for r in range(centre_r - half_r, centre_r + half_r + 1):
        line = ""
        for c in range(centre_c - half_c, centre_c + half_c + 1):
            ch = "#" if raw[r, c] else "."
            if (r, c) in occupied:
                ch = "*" if not raw[r, c] else "!"
            line += ch
        print(f"  {r:4d} {line}")


if __name__ == "__main__":
    a = sys.argv
    main(a[1] if len(a) > 1 else "4813", float(a[2]) if len(a) > 2 else 14.03,
         float(a[3]) if len(a) > 3 else 27.6, int(a[4]) if len(a) > 4 else 30,
         int(a[5]) if len(a) > 5 else 6)