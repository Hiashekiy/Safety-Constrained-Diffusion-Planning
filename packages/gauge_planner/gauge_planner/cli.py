"""Command line entry point.

`plan` runs the diffusion planner, `track` replays a saved plan under the MPCC, `sim`
runs the closed loop headlessly, `panel` serves the browser panel, and `doctor` reports
where the code and the checkpoints were found.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np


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
                      help="world coordinates of the map lower-left corner")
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

    track = sub.add_parser("track", help="replay a saved plan under the MPCC controller")
    track.add_argument("--plan", type=Path, required=True,
                       help="directory written by `plan`: trajectory.npy or .csv, corridor.json")
    track.add_argument("--out", type=Path, default=None,
                       help="write trail.csv, steps.csv and track.json here")
    track.add_argument("--speed", type=float, default=None, help="cruise speed in m/s")
    track.add_argument("--accel-max", type=float, default=None)
    track.add_argument("--horizon", type=int, default=None, help="MPCC stages")
    track.add_argument("--margin", type=float, default=None,
                       help="corridor shrink in metres; the plan is tracked inside it")
    track.add_argument("--rate-hz", type=float, default=10.0, help="control rate")
    track.add_argument("--replan-every", type=float, default=None,
                       help="seconds between replans; replays the same plan from the "
                            "current position")
    track.add_argument("--goal", type=float, nargs=2, default=None, metavar=("X", "Y"),
                       help="goal the replanner aims at; defaults to the saved goal")
    track.add_argument("--json", action="store_true", help="print the result as JSON")

    sim = sub.add_parser("sim", help="run the closed loop headlessly and print a recording")
    sim.add_argument("--map", type=Path, required=True, help="occupancy map: PNG, JPG or NPY")
    sim.add_argument("--start", type=float, nargs=2, required=True, metavar=("X", "Y"))
    sim.add_argument("--goal", type=float, nargs=2, required=True, metavar=("X", "Y"))
    sim.add_argument("--seconds", type=float, default=60.0, help="wall-clock budget")
    sim.add_argument("--speed", type=float, default=None, help="cruise speed in m/s")
    sim.add_argument("--margin", type=float, default=None, help="corridor shrink in metres")
    sim.add_argument("--horizon", type=int, default=None, help="MPCC stages")
    sim.add_argument("--device", default="auto", help="auto, cuda or cpu")
    sim.add_argument("--model", default="standard", choices=("standard", "accelerated"))
    sim.add_argument("--inflation-cells", type=int, default=3)
    sim.add_argument("--clearance-beta", type=float, default=0.0)
    sim.add_argument("--alpha", type=float, default=0.0)
    sim.add_argument("--seed", type=int, default=None)
    sim.add_argument("--resolution-m", type=float, default=0.1)
    sim.add_argument("--origin", type=float, nargs=2, default=(-5.0, -5.0), metavar=("X", "Y"))
    sim.add_argument("--size", type=int, default=None)
    sim.add_argument("--encoding", default="auto")
    sim.add_argument("--out", type=Path, default=None,
                     help="write simulation.json and trail.csv here")
    sim.add_argument("--json", action="store_true", help="print the recording as JSON")

    panel = sub.add_parser("panel", help="serve the browser panel; needs the checkpoints")
    panel.add_argument("--host", default="127.0.0.1")
    panel.add_argument("--port", type=int, default=8765)
    panel.add_argument("--device", default="cuda")
    panel.add_argument("--inflation", type=int, default=3)
    panel.add_argument("--stations", type=int, default=80)
    panel.add_argument("--clearance-beta", type=float, default=0.0)
    panel.add_argument("--alpha", type=float, default=0.0)

    doctor = sub.add_parser("doctor", help="show where code and checkpoints were found")
    doctor.add_argument("--json", action="store_true")
    return parser


def _run_plan(args: argparse.Namespace) -> int:
    from .planner import GaugePlanner, PlanError

    planner = GaugePlanner(device=args.device, model=args.model,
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


def _run_track(args: argparse.Namespace) -> int:
    from .control import ControlFault, load_plan, replay_plan

    try:
        plan = load_plan(args.plan)
    except (OSError, ValueError) as exc:
        print(f"cannot load the plan: {exc}", file=sys.stderr)
        return 2
    goal = None if args.goal is None else np.asarray(args.goal, dtype=np.float64)
    try:
        result = replay_plan(plan, speed=args.speed, accel_max=args.accel_max,
                             horizon=args.horizon, margin=args.margin,
                             replan_every=args.replan_every, replan_goal=goal,
                             rate_hz=args.rate_hz)
    except ControlFault as exc:
        print(f"tracking failed: {exc}", file=sys.stderr)
        return 2
    payload = result.to_dict()
    written = [str(path) for path in result.save(args.out)] if args.out is not None else []
    summary = payload["summary"]
    if args.json:
        print(json.dumps({"summary": summary, "written": written},
                         indent=2, ensure_ascii=False))
        return 0
    verdict = "finished" if summary["finished"] else "stopped"
    print(f"{verdict}: {summary['reason']}, {summary['flight_time_s']:.2f} s, "
          f"{payload['path_length_m']:.2f} m of path")
    print(f"contour error rms {summary['contour_rms_m']:.3f} m, "
          f"max {summary['contour_max_m']:.3f} m, "
          f"min clearance {summary['clear_min_m']:.3f} m")
    print(f"violations {summary['violation_steps']} steps, "
          f"off-corridor fraction {summary['constraint_off_fraction']:.3f}, "
          f"replans {summary['replans']}, path swaps {len(payload['swaps'])}")
    for path in written:
        print(f"  {path}")
    return 0


def _run_sim(args: argparse.Namespace) -> int:
    from .closed_loop import GaugeRealtimeSession, run_closed_loop
    from .mapio import load_occupancy
    from .planner import GaugePlanner, PlanError

    planner = GaugePlanner(device=args.device, model=args.model,
                           inflation_cells=args.inflation_cells,
                           clearance_beta=args.clearance_beta, alpha=args.alpha)
    try:
        occupancy = load_occupancy(args.map, resolution_m=args.resolution_m,
                                   origin_m=args.origin, size=args.size,
                                   encoding=args.encoding)
    except (OSError, ValueError) as exc:
        print(f"cannot read the map: {exc}", file=sys.stderr)
        return 2
    tuning = {}
    for key, value in (("speed", args.speed), ("margin", args.margin),
                       ("horizon", args.horizon)):
        if value is not None:
            tuning[key] = value
    session = GaugeRealtimeSession(planner, occupancy, **tuning)
    try:
        session.start(args.start, args.goal)
        recording = run_closed_loop(session, max_seconds=args.seconds)
    except PlanError as exc:
        print(f"the closed loop stopped: {exc}", file=sys.stderr)
        return 2
    finally:
        session.stop()
    written = {}
    if args.out is not None:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / "simulation.json"
        json_path.write_text(json.dumps(recording, indent=1, ensure_ascii=False),
                             encoding="utf-8")
        written["simulation_json"] = str(json_path)
        trail = np.asarray(recording["trail"], dtype=np.float64)
        trail_path = out / "trail.csv"
        rows = ["index,x_m,y_m"]
        rows += [f"{i},{p[0]:.6f},{p[1]:.6f}" for i, p in enumerate(trail)]
        trail_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        written["trail_csv"] = str(trail_path)
    if args.json:
        print(json.dumps({"recording": {key: value for key, value in recording.items()
                                        if key != "trail"},
                          "written": written}, indent=2, ensure_ascii=False))
        return 0
    print(f"{recording['status']}: {recording['ticks']} control ticks in "
          f"{recording['seconds']:.2f} s, trail {recording['trail_length_m']:.2f} m, "
          f"replans {recording['replans']}")
    print(f"arrived {recording['arrived']}, "
          f"goal distance {recording['goal_distance_m']} m, "
          f"contour rms {recording['metrics'].get('contour_rms_m')} m")
    for name, path in written.items():
        print(f"  {name}: {path}")
    return 0 if recording["arrived"] else 1


def _run_panel(args: argparse.Namespace) -> int:
    from argparse import Namespace

    from .panel import serve

    return serve(Namespace(host=args.host, port=args.port, device=args.device,
                           inflation=args.inflation, stations=args.stations,
                           clearance_beta=args.clearance_beta, alpha=args.alpha))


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
    if args.command == "track":
        return _run_track(args)
    if args.command == "sim":
        return _run_sim(args)
    if args.command == "panel":
        return _run_panel(args)
    return _run_doctor(args)


if __name__ == "__main__":
    raise SystemExit(main())
