"""Command line entry point: `gauge-planner plan` and `gauge-planner doctor`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gauge-planner",
                                     description="Occupancy map plus start and goal in, "
                                                 "trajectory plus convex corridor out.")
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="plan one trajectory")
    plan.add_argument("--map", type=Path, required=True, help="occupancy map: PNG, JPG or NPY")
    plan.add_argument("--start", type=float, nargs=2, required=True, metavar=("X", "Y"),
                      help="start point in world metres")
    plan.add_argument("--goal", type=float, nargs=2, required=True, metavar=("X", "Y"),
                      help="goal point in world metres")
    plan.add_argument("--out", type=Path, required=True, help="output directory")
    plan.add_argument("--device", default="auto", help="auto, cuda or cpu")
    plan.add_argument("--model", default="standard", choices=("standard", "accelerated"),
                      help="standard: 20+80 calls, accelerated: 2+8 calls")
    plan.add_argument("--centre-rule", default="centroid",
                      choices=("centroid", "chebyshev_guide"),
                      help="Gauge centre rule of every region")
    plan.add_argument("--inflation-cells", type=int, default=3,
                      help="safety inflation of the search map, in cells (3 = 0.3 m)")
    plan.add_argument("--clearance-beta", type=float, default=0.0,
                      help="obstacle-clearance weight in the search priority; 0 disables it")
    plan.add_argument("--alpha", type=float, default=0.0,
                      help="weight of the goal-distance term in the search priority; "
                           "0 makes it a pure guidance-field follower")
    plan.add_argument("--clearance-threshold", type=float, default=3.0,
                      help="cells beyond which the clearance risk stops growing")
    plan.add_argument("--stations", type=int, default=80, help="convex regions per guide path")
    plan.add_argument("--seed", type=int, default=None, help="sampling seed")
    plan.add_argument("--resolution-m", type=float, default=0.1, help="map resolution in metres")
    plan.add_argument("--origin", type=float, nargs=2, default=(-5.0, -5.0), metavar=("X", "Y"),
                      help="world coordinates of the map's lower-left corner")
    plan.add_argument("--size", type=int, default=None,
                      help="resample the map to this many cells per side before planning")
    plan.add_argument("--encoding", default="auto", help="auto, cost or ros_map pixel encoding")
    plan.add_argument("--base-checkpoint", type=Path, default=None)
    plan.add_argument("--iris-checkpoint", type=Path, default=None)
    plan.add_argument("--side-checkpoint", type=Path, default=None)
    plan.add_argument("--full-state", type=Path, default=None)
    plan.add_argument("--waypoint-step-m", type=float, default=0.2,
                      help="arc-length spacing of waypoints.csv")
    plan.add_argument("--no-preview", action="store_true", help="skip preview.png")
    plan.add_argument("--json", action="store_true", help="print the metrics as JSON")

    doctor = sub.add_parser("doctor", help="show where code and checkpoints were found")
    doctor.add_argument("--json", action="store_true")
    return parser


def _run_plan(args: argparse.Namespace) -> int:
    from .planner import GaugePlanner, PlanError

    planner = GaugePlanner(device=args.device, model=args.model, centre_rule=args.centre_rule,
                           inflation_cells=args.inflation_cells, stations=args.stations,
                           clearance_beta=args.clearance_beta, alpha=args.alpha,
                           clearance_threshold=args.clearance_threshold,
                           base_checkpoint=args.base_checkpoint,
                           neural_iris_checkpoint=args.iris_checkpoint,
                           side_checkpoint=args.side_checkpoint,
                           full_state_checkpoint=args.full_state)
    try:
        result = planner.plan_file(args.map, start=args.start, goal=args.goal,
                                   seed=args.seed, resolution_m=args.resolution_m,
                                   origin_m=args.origin, size=args.size,
                                   encoding=args.encoding)
    except PlanError as exc:
        print(f"plan failed: {exc}", file=sys.stderr)
        return 2
    written = result.save(args.out, preview=not args.no_preview,
                          waypoint_step_m=args.waypoint_step_m)
    if args.json:
        print(json.dumps({"metrics": result.metrics, "config": result.config,
                          "written": written}, indent=2, ensure_ascii=False))
    else:
        metrics = result.metrics
        print(f"trajectory {metrics['points']} points, {metrics['length_m']:.2f} m, "
              f"inside {metrics['inside_fraction']:.2%}, walls {metrics['wall_hits']}, "
              f"{metrics['seconds']:.1f} s")
        print(f"corridor {metrics['corridor_regions']} convex regions, "
              f"median area {metrics['corridor_area_median_m2']:.2f} m^2")
        for name, path in written.items():
            print(f"  {name}: {path}")
    return 0


def _run_doctor(args: argparse.Namespace) -> int:
    from .paths import doctor

    report = doctor()
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    print(f"package: {report['package']}")
    print(f"vendored code present: {report['vendored_code_present']}")
    for key, entry in report["checkpoints"].items():
        if entry["ok"]:
            print(f"  [ok]      {key:12s} {entry['size_mb']:8.1f} MB  {entry['path']}")
        else:
            print(f"  [missing] {key:12s} {entry['name']}  ({entry['reason']})")
    if not all(entry["ok"] for entry in report["checkpoints"].values()):
        print("searched:")
        for directory in report["search_dirs"]:
            print(f"  {directory}")
        print("set GAUGE_PLANNER_WEIGHTS or pass the checkpoints explicitly")
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "plan":
        return _run_plan(args)
    return _run_doctor(args)


if __name__ == "__main__":
    raise SystemExit(main())
