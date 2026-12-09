"""Sample several plans on a matched dataset maze and write figures plus metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dipper import (  # noqa: E402
    ENCODINGS,
    MapSpec,
    evaluate_path,
    load_cost_map,
    load_map,
    load_policy,
    plan,
    plan_global,
    render_grid,
    render_path,
)


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Run a matched maze through the released DiPPeR weights.")
    parser.add_argument("--checkpoint", type=Path, default=root / "models" / "model_logg_epoch_5_batch_71999.pth")
    parser.add_argument("--map", type=Path, default=root / "assets" / "samples" / "maze_occu_3603.png")
    parser.add_argument("--traj", type=Path, default=root / "assets" / "samples" / "maze_3603_traj_25.npy")
    parser.add_argument("--out-dir", type=Path, default=root / "demo")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6, 7])
    parser.add_argument("--path-steps", default="auto", help="multiple of 4 (>= 8) or 'auto'")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--global-plan", action="store_true")
    parser.add_argument("--encoding", choices=ENCODINGS, default="auto")
    parser.add_argument("--device", default=default_device)
    args = parser.parse_args(argv)

    spec = MapSpec()
    cost = load_cost_map(args.map, spec=spec, encoding=args.encoding)
    image = load_map(args.map, spec=spec, encoding=args.encoding)
    reference = np.load(args.traj).astype(np.float64).T
    start, goal = reference[0], reference[-1]
    parsed_steps = None if str(args.path_steps).lower() == "auto" else int(args.path_steps)

    policy = load_policy(args.checkpoint, device=args.device)
    panels, rows = [], []
    for seed in args.seeds:
        if args.global_plan:
            result = plan_global(
                policy, image, start, goal, spec=spec,
                seed=seed, device=args.device, num_samples=args.num_samples, cost_map=cost,
            )
        else:
            result = plan(
                policy, image, start, goal, spec=spec, path_steps=parsed_steps,
                seed=seed, device=args.device, num_samples=args.num_samples, cost_map=cost,
            )
        metrics = evaluate_path(result.path, cost, spec=spec)
        gap = np.linalg.norm(result.path[:, None, :] - reference[None, :, :], axis=2).min(axis=1).mean()
        record = {"seed": seed, **metrics.as_dict(), "mean_distance_to_reference_m": round(float(gap), 4)}
        rows.append(record)
        panels.append((f"seed {seed}  coll {metrics.collision_fraction:.2f}", result.path))
        print(json.dumps(record, ensure_ascii=False))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_path(
        cost, panels[0][1], spec=spec, out_path=args.out_dir / "plan_seed0.png",
        title=f"DiPPeR plan, seed {args.seeds[0]}", reference_paths=[reference],
    )
    render_grid(cost, panels, spec=spec, out_path=args.out_dir / "grid.png")
    (args.out_dir / "metrics.json").write_text(
        json.dumps(
            {
                "map": str(args.map),
                "trajectory": str(args.traj),
                "num_samples": args.num_samples,
                "path_steps": args.path_steps,
                "global_plan": args.global_plan,
                "runs": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    mean_collision = float(np.mean([row["collision_fraction"] for row in rows]))
    print(f"mean collision fraction over {len(rows)} seeds: {mean_collision:.4f}")
    print(f"figures and metrics written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
