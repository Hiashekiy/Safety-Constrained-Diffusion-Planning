"""Extend the (map, trajectory) pairing table to more maps.

For every trajectory of each requested map the resolver decides whether the
trajectory belongs to that map (\`own\`), was recorded on a different map
(\`shifted\`) or cannot be attributed (\`unresolved\`). The new rows are appended
to the rows of an existing table, so one CSV can drive the whole cache build.

    & $py scripts\build_pairing_table.py --maps 250-399 --base data\traj_map_pairing.csv --out data\traj_map_pairing_200maps.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset

HEADER = ["traj_file", "map_in_name", "traj_index", "map_used", "hits_own", "hits_used", "status"]
MAP_CACHE_RESET_EVERY = 20


def parse_maps(text: str) -> list[int]:
    maps: list[int] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            maps.extend(range(int(lo), int(hi) + 1))
        else:
            maps.append(int(chunk))
    return maps


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", required=True, help="\"250-399\" or \"250,252,260-262\"")
    parser.add_argument("--trajs", type=int, default=100, help="trajectories per map")
    parser.add_argument("--base", type=Path, default=None, help="existing table to copy rows from")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--progress-every", type=int, default=10)
    args = parser.parse_args()

    maps = parse_maps(args.maps)
    rows: list[dict] = read_rows(args.base) if args.base is not None else []
    seen = {(int(row["map_in_name"]), int(row["traj_index"])) for row in rows}
    print("base rows %d from %s" % (len(rows), args.base), flush=True)

    dataset = MazeDataset()
    resolver = dataset.resolver
    statuses: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    started = time.time()
    added = 0

    for index, mid in enumerate(maps, start=1):
        resolver.clear_cache()
        for k in range(args.trajs):
            if (mid, k) in seen:
                continue
            try:
                map_used, hits_own, hits_used, status = resolver.resolve(mid, k)
            except FileNotFoundError:
                failures["missing_file"] += 1
                break
            except Exception as exc:  # keep the sweep going, record the class
                failures[type(exc).__name__] += 1
                continue
            rows.append({
                "traj_file": "maze_%d_traj_%d.npy" % (mid, k),
                "map_in_name": int(mid),
                "traj_index": int(k),
                "map_used": int(map_used),
                "hits_own": int(hits_own),
                "hits_used": int(hits_used),
                "status": status,
            })
            statuses[status] += 1
            added += 1
        if index % args.progress_every == 0:
            elapsed = time.time() - started
            print("  %3d/%d maps  rows +%d  %.1f s  %.4f s/pair  %s"
                  % (index, len(maps), added, elapsed, elapsed / max(added, 1), dict(statuses)),
                  flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    staging = args.out.with_name(args.out.name + ".tmp")
    with staging.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER)
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(args.out)
    print("wrote %d rows to %s (added %d, %.1f s, %s, failures %s)"
          % (len(rows), args.out, added, time.time() - started, dict(statuses), dict(failures)),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
