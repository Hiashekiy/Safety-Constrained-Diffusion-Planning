"""Check that a checkpoint matches this network definition.

Prints the parameter count, the key prefixes and a forward pass, so a wrong file
or a wrong architecture fails loudly instead of degrading quietly.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dipper import DDPMSchedule, MapSpec, REFERENCE_PARAM_COUNT, load_cost_map, load_policy, load_state_dict, parameter_count  # noqa: E402
from dipper.planner import as_condition_image, plan  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate a DiPPeR checkpoint against the network definition.")
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parents[1] / "models" / "model_logg_epoch_5_batch_71999.pth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--map", type=Path, default=Path(__file__).resolve().parents[1] / "assets" / "samples" / "maze_occu_3603.png")
    args = parser.parse_args(argv)

    state = load_state_dict(args.checkpoint)
    prefixes = Counter(key.split(".")[0] for key in state)
    elements = int(sum(int(tensor.numel()) for tensor in state.values()))
    print(f"torch {torch.__version__}  device {args.device}")
    print(f"checkpoint {args.checkpoint}")
    print(f"tensors {len(state)}  elements {elements}  top-level prefixes {dict(prefixes)}")

    policy = load_policy(args.checkpoint, device=args.device)
    total = parameter_count(policy)
    print(f"policy parameters {total}  expected {REFERENCE_PARAM_COUNT}  match {total == REFERENCE_PARAM_COUNT}")

    with torch.no_grad():
        image = torch.zeros(1, 3, 100, 100)
        cond = policy.encode_obs(image, torch.zeros(1, 2), torch.ones(1, 2))
        noise = policy.predict_noise(torch.zeros(1, 160, 2), torch.zeros(1, dtype=torch.long), cond)
    print(f"conditioning shape {tuple(cond.shape)} (expected (1, 516))")
    print(f"noise prediction shape {tuple(noise.shape)} (expected (1, 160, 2))")

    spec = MapSpec()
    cost = load_cost_map(args.map, spec=spec)
    start = (-3.0, -3.0)
    goal = (3.0, 3.0)
    result = plan(policy, as_condition_image(cost.astype("float32")), start, goal, spec=spec, diffusion_steps=20, seed=0, device=args.device)
    print(f"smoke plan with 20 diffusion steps: path {result.path.shape}, "
          f"start {result.path[0].round(3).tolist()}, goal {result.path[-1].round(3).tolist()}")
    print(f"schedule timesteps(100)[:5] {DDPMSchedule.squaredcos_cap_v2().timesteps(100)[:5].tolist()}")

    ok = total == REFERENCE_PARAM_COUNT and tuple(cond.shape) == (1, 516) and tuple(noise.shape) == (1, 160, 2)
    print("OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
