"""Re-centre an existing sample cache with the area centroid of every region.

The centre is a property of the polygon, and the polygon is already stored in
the cache as unit-box halfspaces `A, bias, mask`. The centroid can therefore be
recomputed from that polygon alone, without a Neural-IRIS pass: on one sample the
result matches a full rebuild with `centre_rule="centroid"` to 1e-15, at about
1/18 of the cost. Everything else in the sample - occupancy, GT, guide, kinds,
stations - is carried over unchanged, because no centre rule touches the polygon
or the safe set.

The script writes a new cache directory and never modifies the source, so the
two centre rules can be compared on the same samples.

    & $py scripts\recentre_cache.py --source outputs\sample_cache_160c --out outputs\sample_cache_160c_centroid
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data.sample_cache import (list_cached_samples, read_meta,
                                                save_cached_sample, write_meta)
from safety_diffusion.data.gauge_dataset import load_sample
from safety_diffusion.gauge.mapping import gauge_values
from safety_diffusion.geometry.halfspaces import GeometryError, centroid, vertices_of_halfspaces

STALE_DIAGNOSTICS = ("chebyshev_radius_min", "chebyshev_radius_median", "stage2_moved",
                     "guide_distance_median", "guide_distance_max")


def recentre(sample) -> tuple[object, dict]:
    """Same sample with every region centred on its area centroid."""
    centre = np.array(sample.centre, dtype=np.float64, copy=True)
    shifts = np.zeros(len(centre), dtype=np.float64)
    fallbacks: list[int] = []
    radii = np.zeros(len(centre), dtype=np.float64)
    for index in range(len(centre)):
        edges = sample.mask[index]
        try:
            vertices = vertices_of_halfspaces(sample.A[index][edges], sample.bias[index][edges])
            if vertices is None:
                raise GeometryError("halfspaces do not bound a polygon")
            new_centre = centroid(vertices)
        except GeometryError:
            fallbacks.append(index)
            radii[index] = (sample.bias[index][edges] - sample.A[index][edges] @ centre[index]).min()
            continue
        offsets = sample.bias[index][edges] - sample.A[index][edges] @ new_centre
        if not np.all(offsets > 0.0):
            fallbacks.append(index)
            radii[index] = (sample.bias[index][edges] - sample.A[index][edges] @ centre[index]).min()
            continue
        shifts[index] = float(np.linalg.norm(new_centre - centre[index]))
        centre[index] = new_centre
        radii[index] = float(offsets.min())

    margin = 1.0 - gauge_values(sample.gt_trajectory, centre, sample.A, sample.bias, sample.mask)
    diagnostics = dict(sample.diagnostics)
    for key in STALE_DIAGNOSTICS:
        diagnostics.pop(key, None)
    diagnostics.update({
        "centre_rule": "centroid",
        "radius_kind": "centroid_margin",
        "radius_min": float(radii.min()),
        "radius_median": float(np.median(radii)),
        "min_offset": float(radii.min()),
        "gt_gauge_max": float(gauge_values(sample.gt_trajectory, centre, sample.A, sample.bias,
                                           sample.mask).max()),
        "gt_invalid_regions": int((margin <= 0.0).sum()),
    })
    sample.centre = centre
    sample.gt_inside_margin = margin
    sample.valid_mask = margin > 0.0
    sample.sample_valid = bool(sample.valid_mask.all())
    sample.diagnostics = diagnostics
    return sample, {"shifts": shifts, "fallbacks": fallbacks, "radii": radii}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=500)
    args = parser.parse_args()

    paths = list_cached_samples(args.source)
    if not paths:
        raise FileNotFoundError(f"no cached samples under {args.source}")
    if args.limit is not None:
        paths = paths[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    shifts_all: list[np.ndarray] = []
    radii_all: list[np.ndarray] = []
    fallback_samples = 0
    fallbacks = 0
    invalid_before = 0
    invalid_after = 0
    for index, path in enumerate(paths, start=1):
        sample = load_sample(path)
        invalid_before += int(not sample.sample_valid)
        sample, info = recentre(sample)
        invalid_after += int(not sample.sample_valid)
        if info["fallbacks"]:
            fallback_samples += 1
            fallbacks += len(info["fallbacks"])
        shifts_all.append(info["shifts"])
        radii_all.append(info["radii"])
        mid, k = path.stem.split("_")[1], path.stem.split("_")[3]
        save_cached_sample(sample, args.out, int(mid), int(k))
        if args.progress_every and index % args.progress_every == 0:
            elapsed = time.time() - started
            print("  %5d/%d  %.1f s  %.2f s/sample" % (index, len(paths), elapsed, elapsed / index),
                  flush=True)

    shifts = np.concatenate(shifts_all)
    radii = np.concatenate(radii_all)
    source_meta = read_meta(args.source)
    meta = dict(source_meta)
    meta["centre_rule"] = "centroid"
    meta["samples"] = len(paths)
    meta["pairs"] = [[int(p.stem.split("_")[1]), int(p.stem.split("_")[3])] for p in paths]
    meta["recentre"] = {
        "source": str(args.source),
        "method": "area centroid reconstructed from the stored unit-box halfspaces",
        "samples": len(paths),
        "samples_invalid_before": invalid_before,
        "samples_invalid_after": invalid_after,
        "regions_with_fallback_centre": fallbacks,
        "samples_with_fallback_centre": fallback_samples,
        "centre_shift_m_median": float(np.median(shifts) * 5.0),
        "centre_shift_m_p95": float(np.percentile(shifts, 95) * 5.0),
        "centre_shift_m_max": float(np.max(shifts) * 5.0),
        "radius_m_min": float(radii.min() * 5.0),
        "radius_m_median": float(np.median(radii) * 5.0),
        "seconds": round(time.time() - started, 1),
    }
    write_meta(args.out, meta)
    print(json.dumps(meta["recentre"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
