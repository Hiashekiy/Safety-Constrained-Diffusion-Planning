"""Write the trajectory -> occupancy map pairing table for a range of maps."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_bridge_large as E  # noqa: E402
from traj_map import MapResolver  # noqa: E402

DATA = E.ROOT.parent / "data" / "data_20230908-113959_10k_maps_100_traj" / "data_20230908-113959_10k_maps_100_traj"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--end", type=int, default=250)
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--out", default="data/traj_map_pairing.csv")
    args = ap.parse_args()

    res = MapResolver(DATA, window=args.window)
    out = E.ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    rows = []
    for mid in range(args.start, args.end):
        for k in range(100):
            if not (DATA / f"maze_{mid}_traj_{k}.npy").exists():
                continue
            used, own, hits, status = res.resolve(mid, k)
            counts[status] += 1
            counts[f"shift{used - mid}"] += 1
            rows.append((f"maze_{mid}_traj_{k}.npy", mid, k, used, own, hits, status))
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["traj_file", "map_in_name", "traj_index", "map_used", "hits_own", "hits_used", "status"])
        w.writerows(rows)
    print("maps", args.start, "-", args.end - 1, "trajectories", len(rows), "->", out)
    for key in ("own", "shifted", "unresolved"):
        print(f"  {key}: {counts[key]}")
    shifts = sorted((k, v) for k, v in counts.items() if str(k).startswith("shift"))
    print("  shift histogram:", shifts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
