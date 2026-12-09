"""Command line entry point: plan a path, or check the released weights."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .checkpoint import REFERENCE_PARAM_COUNT, compare_state_dict, load_policy, load_state_dict, parameter_count
from .metrics import evaluate_path
from .planner import DEFAULT_DIFFUSION_STEPS, DEFAULT_PATH_STEPS, plan, plan_global
from .preprocess import ENCODINGS, IMAGE_SCALES, MapSpec, load_cost_map, load_map
from .viz import render_path

DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "models" / "model_logg_epoch_5_batch_71999.pth"


def _load_trajectory(path: Path) -> np.ndarray:
    raw = np.load(str(path)).astype(np.float64)
    traj = raw.T if (raw.ndim == 2 and raw.shape[0] == 2) else raw
    if traj.ndim != 2 or traj.shape[1] != 2:
        raise ValueError(f"expected a (2, T) trajectory of metres in {path}, got shape {raw.shape}")
    return traj


def _reference_distance(path: np.ndarray, reference: np.ndarray) -> float:
    gaps = np.linalg.norm(np.asarray(path)[:, None, :] - np.asarray(reference)[None, :, :], axis=2)
    return float(gaps.min(axis=1).mean())


def _cmd_plan(args, parser: argparse.ArgumentParser) -> int:
    spec = MapSpec()
    cost = load_cost_map(args.map, spec=spec, encoding=args.encoding)
    start, goal, reference = args.start, args.goal, None
    if args.traj is not None:
        reference = _load_trajectory(args.traj)
        if start is None:
            start = [float(v) for v in reference[0]]
        if goal is None:
            goal = [float(v) for v in reference[-1]]
    if start is None or goal is None:
        parser.error("plan needs --start X Y and --goal X Y, or --traj with a (2, T) file that provides both")

    policy = load_policy(args.checkpoint, device=args.device)
    image = load_map(args.map, spec=spec, encoding=args.encoding, image_scale=args.image_scale)
    parsed_steps = None if str(args.path_steps).lower() == "auto" else int(args.path_steps)
    if args.global_plan:
        result = plan_global(
            policy,
            image,
            start,
            goal,
            spec=spec,
            diffusion_steps=args.diffusion_steps,
            seed=args.seed,
            device=args.device,
            num_samples=args.num_samples,
            cost_map=cost,
        )
    else:
        result = plan(
            policy,
            image,
            start,
            goal,
            spec=spec,
            path_steps=parsed_steps,
            diffusion_steps=args.diffusion_steps,
            seed=args.seed,
            device=args.device,
            num_samples=args.num_samples,
            cost_map=cost,
        )
    metrics = evaluate_path(result.path, cost, spec=spec)
    summary = {
        "map": str(args.map),
        "checkpoint": str(args.checkpoint),
        "start": [round(float(v), 4) for v in start],
        "goal": [round(float(v), 4) for v in goal],
        "seed": args.seed,
        "path_steps": result.path_steps,
        "num_samples": args.num_samples,
        "global_plan": args.global_plan,
        "diffusion_steps": args.diffusion_steps,
        "encoding": args.encoding,
        "image_scale": args.image_scale,
        "parameters": parameter_count(policy),
    }
    summary.update(metrics.as_dict())
    if reference is not None:
        summary["mean_distance_to_reference_m"] = round(_reference_distance(result.path, reference), 4)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"metrics written to {args.json_out}")
    if args.out is not None:
        written = render_path(
            cost,
            result.path,
            spec=spec,
            out_path=args.out,
            title=args.title or f"DiPPeR plan, seed {args.seed}",
            reference_paths=None if reference is None else [reference],
        )
        print(f"figure written to {written}")
    if args.fail_on_collision and metrics.collision_fraction > 0.0:
        print("path crosses blocked cells and --fail-on-collision is set", file=sys.stderr)
        return 3
    return 0


def _cmd_check(args) -> int:
    import torch

    state = load_state_dict(args.checkpoint)
    elements = int(sum(int(v.numel()) for v in state.values()))
    policy = load_policy(args.checkpoint, device=args.device)
    report = compare_state_dict(policy.nets.state_dict(), state)
    total = parameter_count(policy)
    print(f"torch {torch.__version__} on {args.device}")
    print(f"checkpoint {args.checkpoint}")
    print(f"tensors {len(state)}  checkpoint elements {elements}  policy parameters {total}")
    print(f"expected parameters {REFERENCE_PARAM_COUNT}  match {total == REFERENCE_PARAM_COUNT}")
    print(f"state_dict comparison ok {report['ok']}")
    return 0 if (report["ok"] and total == REFERENCE_PARAM_COUNT) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dipper.cli",
        description="DiPPeR inference: sample a 2-D path through an occupancy image.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_cmd = sub.add_parser("plan", help="sample one path and report metrics")
    plan_cmd.add_argument("--map", type=Path, required=True, help="occupancy image, 0 free and 100 (or 255) wall")
    plan_cmd.add_argument("--start", nargs=2, type=float, metavar=("X", "Y"), help="start in metres")
    plan_cmd.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"), help="goal in metres")
    plan_cmd.add_argument("--traj", type=Path, help="optional (2, T) npy; its endpoints default start and goal")
    plan_cmd.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    plan_cmd.add_argument("--out", type=Path, help="write a figure here")
    plan_cmd.add_argument("--json", type=Path, dest="json_out", help="write the metrics here")
    plan_cmd.add_argument("--title", default=None)
    plan_cmd.add_argument("--seed", type=int, default=0)
    plan_cmd.add_argument("--path-steps", default=str(DEFAULT_PATH_STEPS), help="multiple of 4 (>= 8) or 'auto'")
    plan_cmd.add_argument("--num-samples", type=int, default=1, help="batch size for parallel candidate selection")
    plan_cmd.add_argument("--global-plan", action="store_true", help="split >8 m routes into <=7 m subgoals")
    plan_cmd.add_argument("--diffusion-steps", type=int, default=DEFAULT_DIFFUSION_STEPS)
    plan_cmd.add_argument("--device", default="cpu")
    plan_cmd.add_argument("--encoding", choices=ENCODINGS, default="auto")
    plan_cmd.add_argument("--image-scale", choices=IMAGE_SCALES, default="raw")
    plan_cmd.add_argument("--fail-on-collision", action="store_true")

    check_cmd = sub.add_parser("check", help="verify that the checkpoint matches the network")
    check_cmd.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    check_cmd.add_argument("--device", default="cpu")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "plan":
        return _cmd_plan(args, parser)
    return _cmd_check(args)


if __name__ == "__main__":
    raise SystemExit(main())
