"""Grow the training set with samples whose region sequence comes from a wrong guide.

Every sample of the sample cache uses the labelled trajectory as the guide, so the
model only ever sees region sequences that agree with the answer it must produce.
At inference the regions come from a searched path built on a guidance-phase
estimate that may be far from the labelled trajectory, and the model puts the
latent at g median 1.6 instead of 0.35 (see docs/主方案_安全引导Gauge扩散规划.md).

This script adds the missing geometry. For a base sample it perturbs the labelled
trajectory in metres (smooth lateral offset plus, in a fraction of the cases, one
detour that pulls the guide into another corridor), searches a collision-free path
on the 0.3 m inflated map with the same field-guided-search machinery the sampler
uses, and rebuilds the 160 regions from that searched path. The searched path,
resampled to 160 points, becomes the supervision target, so the sample is again
self-consistent: "these regions, therefore this smooth path". What changes is that
the regions no longer agree with the labelled trajectory, which is exactly the
deployment geometry.

    python scripts/augment_cache.py --limit 8 --every 1        # quick look
    python scripts/augment_cache.py --every 2                  # full run, in background
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data.gauge_dataset import load_sample, save_sample
from safety_diffusion.data.sample_cache import list_cached_samples
from safety_diffusion.gauge.mapping import gauge_values
from safety_diffusion.sampling import NeuralIRISAdapter
from safety_diffusion.sampling.regions import regions_from_guide, regions_to_unit_box
from safety_diffusion.sampling.safe_guide import (
    DEFAULT_INFLATION_CELLS, map_m_to_unit, search_safe_path, simplify_path, smooth_path,
    unit_to_map_m,
)

WINDOW = 160
STATIONS = 80
MIN_MARGIN = 0.02


def parse_name(stem: str):
    """maze_<mid>_traj_<k> -> (mid, k), or None."""
    parts = stem.split("_")
    if len(parts) < 4 or parts[0] != "maze" or parts[2] != "traj":
        return None
    try:
        return int(parts[1]), int(parts[3])
    except ValueError:
        return None


def resample_arclength(points: np.ndarray, count: int) -> np.ndarray:
    """count points spaced evenly along the polyline, endpoints included."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        raise ValueError("a path needs at least two points")
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 1e-9:
        raise ValueError("the path has zero length")
    targets = np.linspace(0.0, total, int(count))
    return np.stack([np.interp(targets, arc, pts[:, 0]),
                     np.interp(targets, arc, pts[:, 1])], axis=1)


def is_free(blocked: np.ndarray, points_m: np.ndarray) -> bool:
    """True when every point, in the [-5, 5] m frame, sits on a free cell."""
    rows = np.floor((points_m[:, 1] + 5.0) / 0.1).astype(int)
    cols = np.floor((points_m[:, 0] + 5.0) / 0.1).astype(int)
    if (rows < 0).any() or (cols < 0).any():
        return False
    if (rows >= blocked.shape[0]).any() or (cols >= blocked.shape[1]).any():
        return False
    return not bool((blocked[rows, cols] > 0).any())


def jitter_endpoints(metres: np.ndarray, blocked: np.ndarray, rng: np.random.Generator):
    """Displace start and goal the way a guidance-phase estimate would.

    The search follows the guide only through its two endpoints (measured: with a
    2.5 m detoured guide the searched path stays 0.08 m from the label, and lam
    from 0.015 to 1.0 changes that by 1 cm), so the endpoint is where the wrong
    guide enters the region geometry. The magnitude is heavy tailed on purpose:
    half of the samples stay under 0.3 m like a good guide, the rest cover the
    failure cases that produce the g ~ 1.6 geometry.
    """
    scale = rng.choice([0.15, 0.55, 1.10], p=[0.5, 0.35, 0.15])
    for _ in range(30):
        direction = rng.normal(size=2)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        d_start = direction * rng.uniform(0.0, scale) * rng.choice([1.0, -1.0])
        direction = rng.normal(size=2)
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        d_goal = direction * rng.uniform(0.0, scale) * rng.choice([1.0, -1.0])
        trial = np.stack([metres[0] + d_start, metres[-1] + d_goal])
        inside = np.all((trial > 0.05) & (trial < 9.95), axis=1).all()
        if inside and is_free(blocked, trial):
            return d_start, d_goal
    return np.zeros(2), np.zeros(2)


def perturb_guide(gt_unit: np.ndarray, blocked: np.ndarray, rng: np.random.Generator,
                  detour_prob: float):
    """Move the labelled path sideways and its endpoints off the label.

    A detour term is a Gaussian bump in arc length with amplitude up to 1.5 m, and
    the whole path morphs linearly so that it starts and ends on the jittered
    endpoints: the search pins its own first and last point to the guide, so this
    is what carries the endpoint error into the built regions.
    """
    metres = unit_to_map_m(gt_unit)
    seg = np.linalg.norm(np.diff(metres, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    frac = arc / max(float(arc[-1]), 1e-9)
    tangent = np.gradient(metres, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    profile = np.sin(np.pi * frac)

    amp1 = rng.uniform(0.15, 0.60)
    freq1 = rng.uniform(0.5, 1.5)
    phase1 = rng.uniform(0.0, 2.0 * np.pi)
    amp2 = rng.uniform(0.05, 0.25)
    freq2 = rng.uniform(1.5, 4.0)
    phase2 = rng.uniform(0.0, 2.0 * np.pi)
    lateral = profile * (amp1 * np.sin(2.0 * np.pi * freq1 * frac + phase1)
                         + amp2 * np.sin(2.0 * np.pi * freq2 * frac + phase2))

    detour = 0.0
    if rng.random() < float(detour_prob):
        centre = rng.uniform(0.25, 0.75)
        width = rng.uniform(0.10, 0.22)
        detour = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.5))
        lateral = lateral + detour * np.exp(-0.5 * ((frac - centre) / width) ** 2) * profile

    d_start, d_goal = jitter_endpoints(metres, blocked, rng)
    morph = (1.0 - frac)[:, None] * d_start[None, :] + frac[:, None] * d_goal[None, :]
    guide_m = np.clip(metres + normal * lateral[:, None] + morph, 0.02, 9.98)
    guide_m[0] = metres[0] + d_start
    guide_m[-1] = metres[-1] + d_goal
    info = {
        "guide_lateral_max_m": round(float(np.abs(lateral).max()), 4),
        "guide_detour_m": round(detour, 4),
        "start_shift_m": round(float(np.linalg.norm(d_start)), 4),
        "goal_shift_m": round(float(np.linalg.norm(d_goal)), 4),
    }
    return map_m_to_unit(guide_m), info


def build_augmented(base, adapter, rng, attempts: int, detour_prob: float):
    """Return (sample, guide info, search info, failure reason)."""
    gt_unit = np.asarray(base.gt_trajectory, dtype=np.float64)
    reason = "attempts_exhausted"
    for _ in range(max(int(attempts), 1)):
        guide_unit, guide_info = perturb_guide(gt_unit, base.blocked, rng, detour_prob)
        try:
            path_m, search_info = search_safe_path(base.blocked, guide_unit,
                                                   inflation_cells=DEFAULT_INFLATION_CELLS)
        except Exception as exc:
            reason = "search:" + type(exc).__name__
            continue
        path_m = simplify_path(smooth_path(path_m, iterations=3), tolerance_m=0.05)
        try:
            target_unit = map_m_to_unit(resample_arclength(path_m, WINDOW))
        except ValueError as exc:
            reason = "resample:" + str(exc)
            continue
        try:
            seq, stations_m = regions_from_guide(target_unit * 5.0, base.blocked, adapter,
                                                 stations=STATIONS, on_invalid="copy_previous")
        except Exception as exc:
            reason = "regions:" + type(exc).__name__
            continue
        A, bias, centre, mask = regions_to_unit_box(seq)
        g = gauge_values(target_unit, centre, A, bias, mask)
        margin = 1.0 - g
        if not bool((margin > 0.0).all()):
            reason = "target_outside_regions"
            continue
        if float(margin.min()) < MIN_MARGIN:
            reason = "target_margin_below_%0.3f" % MIN_MARGIN
            continue

        diagnostics = dict(base.diagnostics)
        diagnostics.update(guide_info)
        diagnostics.update({
            "augmented": True,
            "augmentation": "perturbed_gt_guide",
            "search_status": search_info.get("status"),
            "search_inflation_cells": int(search_info.get("inflation_cells", -1)),
            "searched_length_m": round(float(search_info.get("searched_length_m", float("nan"))), 4),
            "guide_wall_hits": int(search_info.get("guide_wall_hits", -1)),
            "guide_length_m": round(float(search_info.get("guide_length_m", float("nan"))), 4),
            "target_gt_offset_m": round(
                float(np.linalg.norm(target_unit - gt_unit, axis=1).mean()), 4),
            "gt_gauge_max": round(float(g.max()), 4),
            "gt_gauge_median": round(float(np.median(g)), 4),
            "gt_invalid_regions": 0,
            "gt_margin_min": round(float(margin.min()), 4),
        })
        sample = dataclasses.replace(
            base,
            start=target_unit[0].copy(),
            goal=target_unit[-1].copy(),
            gt_trajectory=target_unit,
            guide_trajectory=guide_unit,
            A=A, bias=bias, mask=mask, centre=centre,
            kinds=list(seq.kinds),
            gt_inside_margin=margin,
            valid_mask=margin > 0.0,
            sample_valid=True,
            stations_m=stations_m,
            diagnostics=diagnostics,
        )
        # how far the labelled trajectory sits inside the augmented regions:
        # near 0 means the regions still agree with the label, so the sample is
        # a duplicate of the base one and teaches nothing new
        gt_under_aug = gauge_values(gt_unit, centre, A, bias, mask)
        sample.diagnostics["gt_gauge_median_under_aug"] = round(float(np.median(gt_under_aug)), 4)
        sample.diagnostics["gt_outside_fraction_under_aug"] = round(float((gt_under_aug > 1).mean()), 4)
        return sample, guide_info, search_info, None
    return None, {}, {}, reason


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "outputs" / "sample_cache_160c")
    parser.add_argument("--every", type=int, default=2,
                        help="augment one of every N base samples")
    parser.add_argument("--variants", type=int, default=1, help="augmented copies per base sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--detour-prob", type=float, default=0.35)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    bases = [p for p in list_cached_samples(args.cache_dir) if "_aug" not in p.stem]
    bases = [p for i, p in enumerate(bases) if i % max(args.every, 1) == 0]
    if args.limit is not None:
        bases = bases[: int(args.limit)]
    print("base samples selected: %d (every %d, variants %d)"
          % (len(bases), args.every, args.variants), flush=True)

    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu")
    failures: Counter[str] = Counter()
    written = 0
    started = time.time()
    summary = []

    for index, path in enumerate(bases, start=1):
        parsed = parse_name(path.stem)
        if parsed is None:
            failures["unparsable_name"] += 1
            continue
        mid, k = parsed
        base = load_sample(path)
        for variant in range(max(args.variants, 1)):
            rng = np.random.default_rng([int(args.seed), mid, k, variant])
            sample, guide_info, search_info, reason = build_augmented(
                base, adapter, rng, args.attempts, args.detour_prob)
            if sample is None:
                failures[str(reason)] += 1
                continue
            out = path.with_name("maze_%d_traj_%d_aug%d.npz" % (mid, k, variant))
            if not args.dry_run:
                save_sample(sample, out, compressed=False)
            written += 1
            summary.append({"mid": mid, "traj": k, "variant": variant, "file": out.name,
                            "searched_length_m": sample.diagnostics["searched_length_m"],
                            "guide_wall_hits": sample.diagnostics["guide_wall_hits"],
                            "gauge_max": sample.diagnostics["gt_gauge_max"],
                            "gauge_median": sample.diagnostics["gt_gauge_median"],
                            "margin_min": sample.diagnostics["gt_margin_min"],
                            "target_gt_offset_m": sample.diagnostics["target_gt_offset_m"],
                            "gt_gauge_median_under_aug": sample.diagnostics["gt_gauge_median_under_aug"],
                            **guide_info})
        if index % max(args.progress_every, 1) == 0:
            elapsed = time.time() - started
            print("  %5d/%d bases  written %5d  %.1f s  %.2f s/base  %s"
                  % (index, len(bases), written, elapsed, elapsed / index, dict(failures)),
                  flush=True)

    elapsed = time.time() - started
    report = {
        "cache_dir": str(args.cache_dir),
        "every": args.every,
        "variants": args.variants,
        "seed": args.seed,
        "detour_prob": args.detour_prob,
        "bases": len(bases),
        "written": written,
        "failures": dict(failures),
        "seconds": round(elapsed, 1),
        "seconds_per_sample": round(elapsed / max(len(bases), 1), 3),
        "samples": summary,
    }
    if not args.dry_run:
        target = args.cache_dir / "augment_meta.json"
        staging = target.with_name(target.name + ".tmp")
        staging.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        staging.replace(target)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2,
                     ensure_ascii=False), flush=True)
    if summary:
        print("target offset from label: median %.2f m  gauge median %.2f  "
              "label g under augmented regions: median %.2f, outside fraction %.2f  "
              "guides crossing a wall %d/%d"
              % (float(np.median([s["target_gt_offset_m"] for s in summary])),
                 float(np.median([s["gauge_median"] for s in summary])),
                 float(np.median([s["gt_gauge_median_under_aug"] for s in summary])),
                 float(np.median([s["gt_outside_fraction_under_aug"] if "gt_outside_fraction_under_aug" in s else 0.0 for s in summary])),
                 int(sum(1 for s in summary if s["guide_wall_hits"] > 0)), len(summary)),
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
