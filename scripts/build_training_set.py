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

from scipy.ndimage import distance_transform_edt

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
RESOLUTION_M = 0.1
GUIDE_CLEARANCE_M = 0.10


def clearance_of(blocked):
    return distance_transform_edt(np.asarray(blocked) == 0) * RESOLUTION_M


def sample_cells(points, blocked):
    ci = np.clip(np.floor(points[:, 0] / RESOLUTION_M).astype(int), 0, blocked.shape[1] - 1)
    ri = np.clip(np.floor(points[:, 1] / RESOLUTION_M).astype(int), 0, blocked.shape[0] - 1)
    return ri, ci


def jittered_guide(traj_m, blocked, clearance, rng, max_amplitude,
                   need=GUIDE_CLEARANCE_M):
    """Return (guide, mean offset) with a smooth sideways drift that stays free.

    The drift is a low-frequency lateral field tapered to zero at both ends, clamped
    per point by the local clearance, and shrunk until the shifted path is collision
    free. A zero amplitude returns the input unchanged.
    """
    traj_m = np.asarray(traj_m, dtype=np.float64)
    if max_amplitude <= 0.0:
        return traj_m, 0.0
    anchor = traj_m + 0.5 * 10.0
    ri, ci = sample_cells(anchor, blocked)
    free = np.clip(clearance[ri, ci] - need, 0.0, None)
    tang = np.gradient(traj_m, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)
    s = np.linspace(0.0, 1.0, len(traj_m))
    lobes = float(rng.integers(1, 3))
    shape = np.abs(np.sin(np.pi * s)) ** 0.5 * np.sin(2.0 * np.pi * lobes * s + rng.uniform(0.0, 2.0 * np.pi))
    target = rng.uniform(0.6, 1.0) * float(max_amplitude)
    for scale in (1.0, 0.75, 0.5, 0.3, 0.18, 0.1):
        offset = np.clip(target * scale * shape, -free, free)
        if not np.any(offset):
            continue
        cand = traj_m + offset[:, None] * normal
        cri, cci = sample_cells(cand + 0.5 * 10.0, blocked)
        if blocked[cri, cci].any() or float(clearance[cri, cci].min()) < need:
            continue
        return cand, float(np.abs(offset).mean())
    return traj_m, 0.0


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
    parser.add_argument("--guide-shift", type=float, default=0.0,
                        help="max sideways drift in metres applied to the guide used to "
                             "build the regions; 0 keeps the guide equal to the GT")
    parser.add_argument("--guide-shift-seed", type=int, default=0)
    args = parser.parse_args()

    if args.resume and args.cache_dir is None:
        parser.error("--resume needs --cache-dir")

    pairs = read_pairs(args.limit, args.pairs_csv)
    dataset = MazeDataset()
    adapter = make_iris_adapter(crop_m=2.0, patch_size=128, device="cpu")

    previous = read_meta(args.cache_dir) if (args.cache_dir is not None and args.resume) else {}
    known_rejected = {(int(entry["mid"]), int(entry["traj"])): entry
                      for entry in previous.get("rejected", [])}

    shift_rng = np.random.default_rng(args.guide_shift_seed)
    shift_sizes: list[float] = []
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
            "guide_shift_max": float(args.guide_shift),
            "guide_shift_mean": round(float(np.mean(shift_sizes)), 4) if shift_sizes else 0.0,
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

        candidates: list[tuple[object, float]] = [(None, 0.0)]
        if args.guide_shift > 0.0:
            blocked, traj_m, _pair = dataset.sample(mid, k)
            clearance = clearance_of(blocked)
            candidates = []
            for amplitude in (args.guide_shift, args.guide_shift / 2.0, args.guide_shift / 4.0):
                shifted, shift_mean = jittered_guide(traj_m, blocked, clearance,
                                                     shift_rng, amplitude)
                candidates.append((shifted, shift_mean))
            candidates.append((traj_m, 0.0))

        sample = None
        failure: tuple[str, str] | None = None
        for guide_m, shift_mean in candidates:
            try:
                attempt = build_gauge_sample(mid, k, dataset=dataset, adapter=adapter,
                                             guide_trajectory=guide_m)
            except TrajectoryTooShortError as exc:
                failure = ("trajectory_too_short", str(exc))
                break
            except InvalidMapPairError as exc:
                failure = ("map_pairing", str(exc))
                break
            except NeuralIRISError as exc:
                failure = ("neural_iris", str(exc))
                break
            except RegionValidityError as exc:
                failure = ("region_geometry", str(exc))
                break
            except Exception as exc:  # keep the sweep going, but do not hide the class
                failure = (type(exc).__name__, str(exc))
                break
            if attempt.sample_valid:
                sample = attempt
                shift_sizes.append(float(shift_mean))
                break
            failure = ("gt_outside_regions",
                       f"{int((~attempt.valid_mask).sum())} GT points outside")

        if sample is None:
            reason, detail = failure or ("gt_outside_regions", "no valid shift")
            reasons[reason] += 1
            rejected.append({"mid": mid, "traj": k, "reason": reason, "detail": detail})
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
