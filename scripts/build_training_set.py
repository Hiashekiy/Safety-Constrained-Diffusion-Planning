"""Build the full training set and report what survives the filters.

For every (map, trajectory) pair of the pairing table this builds the 160-region
sample exactly as training does, and reports how many samples survive, why the
others are rejected, the largest halfspace count and the memory the retained
samples occupy.

With `--cache-dir` every accepted sample is written to disk as one uncompressed
`.npz`, and `cache_meta.json` records what the build kept and rejected, so
`scripts/train_gauge.py` can train from the cache without rebuilding the
48-minute preprocessing. `--resume` reuses what is already in the cache.

    & $py scripts\build_training_set.py --limit 20
    & $py scripts\build_training_set.py --out outputs\training_set_report.json
    & $py scripts\build_training_set.py --cache-dir outputs\sample_cache --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import InvalidMapPairError, MazeDataset
from safety_diffusion.data.gauge_dataset import (TrajectoryTooShortError, build_gauge_sample,
                                                 load_sample)
from safety_diffusion.data.sample_cache import (
    read_meta, sample_path, save_cached_sample, write_meta,
)
from safety_diffusion.gauge import phase_table
from safety_diffusion.geometry.regions import RegionValidityError
from safety_diffusion.sampling import make_iris_adapter
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISError

PAIRING_CSV = ROOT / "data" / "traj_map_pairing.csv"
CACHE_RESET_EVERY = 100


def read_pairs(limit: int | None, path: Path = PAIRING_CSV) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            pairs.append((int(row["map_in_name"]), int(row["traj_index"])))
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def sample_bytes(sample) -> int:
    total = 0
    for name in ("occupancy", "blocked", "start", "goal", "gt_trajectory",
                 "guide_trajectory", "A", "bias", "mask", "centre",
                 "gt_inside_margin", "valid_mask", "stations_m"):
        total += int(np.asarray(getattr(sample, name)).nbytes)
    return total


def process_rss_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only build the first N pairs")
    parser.add_argument("--out", type=Path, default=None, help="write the report as JSON")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="store every accepted sample as an .npz plus cache_meta.json")
    parser.add_argument("--resume", action="store_true",
                        help="reuse the samples and rejections already in --cache-dir")
    parser.add_argument("--pairs-csv", type=Path, default=PAIRING_CSV,
                        help="pairing table to read the (map, trajectory) pairs from")
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--centre-rule", choices=("centroid", "chebyshev_guide"), default=None,
                        help="Gauge centre rule; the default is the library default (area centroid)")
    args = parser.parse_args()

    if args.resume and args.cache_dir is None:
        parser.error("--resume needs --cache-dir")

    pairs = read_pairs(args.limit, args.pairs_csv)
    dataset = MazeDataset()
    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device="cpu")

    previous = read_meta(args.cache_dir) if (args.cache_dir is not None and args.resume) else {}
    known_rejected = {(int(entry["mid"]), int(entry["traj"])): entry
                      for entry in previous.get("rejected", [])}

    reasons: Counter[str] = Counter()
    rejected: list[dict] = []
    kept_pairs: list[list[int]] = []
    kept_bytes = 0
    kept = 0
    reused = 0
    max_edges = 0
    edge_histogram: Counter[int] = Counter()
    started = time.time()

    def record_kept(sample, mid: int, k: int) -> None:
        nonlocal kept, kept_bytes, max_edges
        kept += 1
        kept_pairs.append([int(mid), int(k)])
        kept_bytes += sample_bytes(sample)
        edges = int(sample.A.shape[1])
        max_edges = max(max_edges, edges)
        edge_histogram[edges] += 1

    def build_report(complete: bool) -> dict:
        elapsed = time.time() - started
        return {
            "pairs_attempted": len(rejected) + kept,
            "pairs_total": len(pairs),
            "complete": complete,
            "kept": kept,
            "reused_from_cache": reused,
            "rejected": len(rejected),
            "rejection_reasons": dict(reasons),
            "max_halfspaces": max_edges,
            "halfspace_histogram": {str(k): v for k, v in sorted(edge_histogram.items())},
            "retained_array_mb": round(kept_bytes / (1024 * 1024), 2),
            "seconds": round(elapsed, 1),
            "seconds_per_pair": round(elapsed / max(len(rejected) + kept, 1), 3),
            "process_rss_mb": process_rss_mb(),
        }

    def write_report(complete: bool) -> None:
        if args.out is None:
            return
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"report": build_report(complete), "rejected": rejected},
                                       indent=2, ensure_ascii=False), encoding="utf-8")

    def write_cache(complete: bool) -> None:
        if args.cache_dir is None:
            return
        meta = {
            "complete": complete,
            "centre_rule": "centroid" if args.centre_rule is None else args.centre_rule,
            "schedule": phase_table(),
            "samples": kept,
            "pairs": kept_pairs,
            "rejected": rejected,
            "max_halfspaces": max_edges,
            "report": build_report(complete),
        }
        write_meta(args.cache_dir, meta)

    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)

    for index, (mid, k) in enumerate(pairs, start=1):
        if index % CACHE_RESET_EVERY == 0:
            dataset.resolver.clear_cache()

        cached_path = None if args.cache_dir is None else sample_path(args.cache_dir, mid, k)
        if cached_path is not None and args.resume and cached_path.is_file():
            reused += 1
            record_kept(load_sample(cached_path), mid, k)
            continue
        if args.resume and (int(mid), int(k)) in known_rejected:
            entry = known_rejected[(int(mid), int(k))]
            reasons[entry["reason"]] += 1
            rejected.append(entry)
            continue

        try:
            sample = build_gauge_sample(mid, k, dataset=dataset, adapter=adapter,
                                        centre_rule=args.centre_rule)
        except TrajectoryTooShortError as exc:
            reasons["trajectory_too_short"] += 1
            rejected.append({"mid": mid, "traj": k, "reason": "trajectory_too_short",
                             "detail": str(exc)})
            continue
        except InvalidMapPairError as exc:
            reasons["map_pairing"] += 1
            rejected.append({"mid": mid, "traj": k, "reason": "map_pairing", "detail": str(exc)})
            continue
        except NeuralIRISError as exc:
            reasons["neural_iris"] += 1
            rejected.append({"mid": mid, "traj": k, "reason": "neural_iris", "detail": str(exc)})
            continue
        except RegionValidityError as exc:
            reasons["region_geometry"] += 1
            rejected.append({"mid": mid, "traj": k, "reason": "region_geometry", "detail": str(exc)})
            continue
        except Exception as exc:  # keep the sweep going, but do not hide the class
            reasons[f"other:{type(exc).__name__}"] += 1
            rejected.append({"mid": mid, "traj": k, "reason": type(exc).__name__, "detail": str(exc)})
            continue

        if not sample.sample_valid:
            reasons["gt_outside_regions"] += 1
            rejected.append({"mid": mid, "traj": k, "reason": "gt_outside_regions",
                             "detail": f"{int((~sample.valid_mask).sum())} GT points outside"})
            continue

        if args.cache_dir is not None:
            save_cached_sample(sample, args.cache_dir, mid, k)
        record_kept(sample, mid, k)

        if args.progress_every and index % args.progress_every == 0:
            elapsed = time.time() - started
            print("  %5d/%d  kept %5d  rejected %5d  %.1f s  %.2f s/sample"
                  % (index, len(pairs), kept, index - kept, elapsed, elapsed / index), flush=True)
            write_report(complete=False)
            write_cache(complete=False)

    report = build_report(complete=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    write_report(complete=True)
    write_cache(complete=True)
    if args.out is not None:
        print("wrote", args.out)
    if args.cache_dir is not None:
        print("cache written to", args.cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
