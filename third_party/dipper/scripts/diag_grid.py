"""Print the local occupancy grid around a point plus the path cells."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(REPO_ROOT / "pathsafe_ellipse-3.0.0"))
sys.path.insert(0, str(REPO_ROOT / "src"))

import ellipsenet.geometry.bridge as B  # noqa: E402
from maze_pilot.coords import arc_length_resample  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"


def main(mid: str, cx: float, cy: float, span: int, res: float = 0.25) -> None:
    occ = DATA_DIR / f"maze_occu_{mid}.png"
    raw = (np.asarray(Image.open(occ)) >= 50).astype(np.uint8)
    blocked = np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1)
    print("raw shape", raw.shape, "blocked shape", blocked.shape, "raw occupancy", round(float(raw.mean()), 3))
    traj = np.load(sorted(DATA_DIR.glob(f"maze_{mid}_traj_*.npy"))[0]).T.astype(np.float64)
    px_col = (traj[:, 0] + 5.0) / 0.1 * 2 + 0.5
    px_row = (traj[:, 1] + 5.0) / 0.1 * 2 + 0.5
    pts_m = np.stack([px_col * res, px_row * res], axis=1)

    c = int(round(cy / res)); r = int(round(cx / res))
    print(f"centre cell (row={c}, col={r}) = ({cx:.2f}, {cy:.2f}) blocked={blocked[c, r]}")
    print("legend: # blocked, . free, * path cell, o centre")
    for rr in range(c - span, c + span + 1):
        line = ""
        for cc in range(r - span, r + span + 1):
            ch = "#" if blocked[rr, cc] else "."
            if rr == c and cc == r:
                ch = "o"
            line += ch
        print(f"  row {rr:4d}: {line}")

    # raw resolution view
    rc, rr_ = int(cx / (2 * res)), int(cy / (2 * res))
    print(f"raw cell (row={rr_}, col={rc}) blocked={raw[rr_, rc]}")
    for y in range(rr_ - span // 2, rr_ + span // 2 + 1):
        line = ""
        for x in range(rc - span // 2, rc + span // 2 + 1):
            line += "#" if raw[y, x] else "."
        print(f"  raw row {y:4d}: {line}")

    # do path points land on blocked cells?
    bad = [(i, p) for i, p in enumerate(pts_m) if blocked[int(round(p[1] / res)), int(round(p[0] / res))]]
    print("path stations landing on blocked cells:", [(i, round(float(p[0]), 2), round(float(p[1]), 2)) for i, p in bad][:12])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "4813",
         float(sys.argv[2]) if len(sys.argv) > 2 else 14.03,
         float(sys.argv[3]) if len(sys.argv) > 3 else 27.6,
         int(sys.argv[4]) if len(sys.argv) > 4 else 7)