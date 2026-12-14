"""Real-map regression for the 2D FIRI safe corridor (plan section 10.4).

The script runs the production path end to end on maps from the maze dataset:
Neural-IRIS local regions along a dataset trajectory, then the corridor
assembly. Each case records staged timings, the mode of every pair, the
inradius distribution, the safety checks and the 160-piece sequence validity.
The report is a Markdown table plus a JSON record.

    python scripts/corridor_regression.py --all --json out/corridor/regression.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safety_diffusion.corridor import (CorridorError, DEFAULT_CONFIG, build_corridor,
                                       make_local_region)
from safety_diffusion.data.maze_dataset import MazeDataset
from safety_diffusion.geometry.regions import RegionValidityError
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISAdapter
from safety_diffusion.sampling.regions import MAP_SIZE_M, regions_from_guide_detailed

RESOLUTION_M = 0.1

# (label, map id, trajectory, station stride, expected outcome, rationale). The stride
# subsamples the 80 stations so consecutive local regions stop overlapping, which is
# the only way an adjacent pair on this dataset reaches the FIRI bridge branch.
CASES = (
    ("open", 201, 0, 1, "ok", "lowest trajectory detour, long straight free channel"),
    ("dense", 200, 0, 1, "ok", "first pairing key, typical wall density"),
    ("narrow", 235, 0, 1, "ok", "highest detour 7.9, tight turns between blocks"),
    ("detour", 212, 0, 1, "ok", "detour 6.3 around a long wall"),
    ("bridge", 235, 0, 17, "ok", "every seventeenth station, three pairs need FIRI"),
    ("bridge-fail", 235, 0, 18, "BRIDGE_INTERSECTION_INVALID",
     "one station further apart, the anchor hull swallows an obstacle point"),
    ("anchor-fail", 212, 0, 17, "ANCHOR_CONSTRUCTION_FAILED",
     "anchor radius collapses inside a narrow cell"),
    ("upstream-fail", 205, 0, 1, "RegionValidityError",
     "the adapter's own overlap O_45 degenerates before the corridor runs"),
)


def _stats(values) -> dict:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"min": 0.0, "median": 0.0, "max": 0.0}
    return {"min": float(array.min()), "median": float(np.median(array)),
            "max": float(array.max())}


def one_case(dataset: MazeDataset, adapter: NeuralIRISAdapter, mid: int, k: int,
             stride: int = 1, config=DEFAULT_CONFIG) -> dict:
    blocked, trajectory, pair = dataset.sample(mid, k)
    points = np.asarray(trajectory, dtype=np.float64)
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    straight = float(np.linalg.norm(points[-1] - points[0]))
    record: dict = {"map": mid, "trajectory": k, "stride": stride,
                    "map_used": pair[0], "status": pair[3],
                    "occupancy": float(np.mean(blocked)),
                    "detour": length / max(straight, 1e-9)}
    started = time.perf_counter()
    sequence, stations, iris_regions = regions_from_guide_detailed(
        trajectory, blocked, adapter, on_invalid="raise")
    record["seconds_local"] = time.perf_counter() - started
    record["local_regions"] = len(iris_regions)
    # regions_from_guide_detailed returns stations in the [-5, 5] m frame while the
    # adapter polygons and the occupancy grid use metres from the map origin.
    stations = stations + 0.5 * MAP_SIZE_M
    keep = list(range(0, len(iris_regions), stride))
    locals_ = [make_local_region(iris_regions[index].A, iris_regions[index].bias,
                                 station=stations[index], index=position,
                                 config=config)
               for position, index in enumerate(keep)]
    record["pieces_expected"] = 2 * len(locals_)
    started = time.perf_counter()
    result = build_corridor(locals_, blocked=blocked, config=config, resolution_m=RESOLUTION_M)
    record["seconds_corridor"] = time.perf_counter() - started
    record["pieces"] = len(result.pieces)
    record["bridges"] = result.bridge_pairs
    record["modes"] = [diagnostics.mode for diagnostics in result.diagnostics]
    record["piece_inradius"] = _stats(piece.inradius for piece in result.pieces)
    record["overlap_inradius"] = _stats(diagnostics.overlap_inradius
                                        for diagnostics in result.diagnostics)
    record["bridge_iterations"] = [diagnostics.bridge_iterations
                                   for diagnostics in result.diagnostics
                                   if diagnostics.mode == "bridge"]
    record["bridge_seconds"] = [diagnostics.seconds for diagnostics in result.diagnostics
                                if diagnostics.mode == "bridge"]
    record["start_inside"] = bool(np.all(result.pieces[0].A @ stations[keep[0]]
                                        <= result.pieces[0].bias + 1e-9))
    record["goal_inside"] = bool(np.all(result.pieces[-1].A @ stations[keep[-1]]
                                       <= result.pieces[-1].bias + 1e-9))
    record["sequence_valid"] = None
    if len(result.pieces) == 160:
        record["sequence_valid"] = bool(result.to_region_sequence().valid)
    record["ok"] = bool(record["pieces"] == record["pieces_expected"]
                        and record["start_inside"] and record["goal_inside"]
                        and record["sequence_valid"] in (True, None))
    return record


def run_case(dataset: MazeDataset, adapter: NeuralIRISAdapter, label: str, mid: int, k: int,
             stride: int, expect: str, rationale: str, config=DEFAULT_CONFIG) -> dict:
    started = time.perf_counter()
    try:
        record = one_case(dataset, adapter, mid, k, stride=stride, config=config)
    except (CorridorError, RegionValidityError) as error:
        code = getattr(error, "code", type(error).__name__)
        record = {"map": mid, "trajectory": k, "stride": stride, "ok": False,
                  "failure": str(code), "message": str(getattr(error, "message", error))[:160]}
    except Exception as error:  # noqa: BLE001 - the report wants every failure recorded
        record = {"map": mid, "trajectory": k, "stride": stride, "ok": False,
                  "failure": type(error).__name__, "message": str(error)[:160],
                  "traceback": traceback.format_exc()[-600:]}
    record["label"] = label
    record["expected"] = expect
    record["rationale"] = rationale
    observed = "ok" if record.get("ok") else record.get("failure")
    record["pass"] = observed == expect
    record["seconds_total"] = time.perf_counter() - started
    return record


def markdown(records, config=DEFAULT_CONFIG) -> str:
    lines = ["| case | map | traj | stride | pieces | modes | bridge iters | inradius min/med/max "
             "| local s | corridor s | observed | note |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for record in records:
        modes = record.get("modes") or []
        counts = f"{modes.count('overlap')}/{modes.count('bridge')}" if modes else "-"
        inradius = record.get("piece_inradius") or {}
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {}/{}/{} | {} | {} | {} | {} |".format(
            record["label"], record["map"], record["trajectory"], record["stride"],
            record.get("pieces", "-"), counts,
            record.get("bridge_iterations") or "-",
            _stat(inradius, "min"), _stat(inradius, "median"), _stat(inradius, "max"),
            _seconds(record.get("seconds_local")),
            _seconds(record.get("seconds_corridor")),
            ("ok" if record.get("ok") else str(record.get("failure", "fail")))
            + ("" if record.get("pass") else " (unexpected)"),
            record.get("message", "") or record.get("rationale", "")))
    built = [record for record in records if record.get("ok")]
    passed = [record for record in records if record.get("pass")]
    lines.append("")
    lines.append(f"{len(passed)} of {len(records)} cases match their expected outcome; "
                 f"median corridor time {_median([r['seconds_corridor'] for r in built]):.3f} s; "
                 f"inherited obstacle tolerance {config.inherited_obstacle_tolerance:.3f} m.")
    return "\n".join(lines)


def _stat(stats, key) -> str:
    value = stats.get(key)
    return "-" if value is None else f"{value:.3f}"


def _seconds(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def _median(values) -> float:
    return float(np.median(values)) if len(values) else 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true",
                        help="run every map in the pairing table instead of the fixed cases")
    parser.add_argument("--limit", type=int, default=None, help="cap the number of maps with --all")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    dataset = MazeDataset()
    adapter = NeuralIRISAdapter()
    records = []
    if args.all:
        keys = sorted(dataset._pairing)
        seen = []
        for mid, k in keys:
            if mid not in seen:
                seen.append(mid)
        if args.limit:
            seen = seen[:args.limit]
        for mid in seen:
            _, k = next(key for key in keys if key[0] == mid)
            record = run_case(dataset, adapter, "all", mid, k, 1, "ok", "sweep")
            records.append(record)
            print(json.dumps({key: record.get(key) for key in
                              ("map", "trajectory", "pieces", "bridges", "ok",
                               "seconds_corridor", "failure")}))
    else:
        for label, mid, k, stride, expect, rationale in CASES:
            record = run_case(dataset, adapter, label, mid, k, stride, expect, rationale)
            records.append(record)
            print(json.dumps({key: record.get(key) for key in
                              ("label", "map", "trajectory", "pieces", "bridges", "ok",
                               "pass", "seconds_local", "seconds_corridor", "failure")}))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(records, indent=2), encoding="utf-8")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(markdown(records), encoding="utf-8")
    return 0 if all(record.get("pass") for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
