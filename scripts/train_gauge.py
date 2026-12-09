"""Small-scale formal training run on real samples.

    & $py scripts\train_gauge.py --limit 16 --steps 20 --batch-size 4

Reports the noise MSE per step, the gradient norm of the side branch, how far
the side-branch parameters moved, and a checksum proving the frozen DiPPeR
weights did not change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.sampling import NeuralIRISAdapter
from safety_diffusion.training import TrainConfig, train

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=16, help="number of pairing rows to use")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "gauge_train_small")
    args = parser.parse_args()

    import csv

    pairs = []
    with (ROOT / "data" / "traj_map_pairing.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            pairs.append((int(row["map_in_name"]), int(row["traj_index"])))
            if len(pairs) >= args.limit:
                break

    config = TrainConfig(checkpoint=CHECKPOINT, output_dir=args.out, pairs=pairs,
                         steps=args.steps, batch_size=args.batch_size,
                         learning_rate=args.lr, seed=args.seed)
    summary = train(config, dataset=MazeDataset(),
                    adapter=NeuralIRISAdapter(crop_m=2.0, patch_size=128, device="cpu"))

    print("samples kept %d, rejected %d" % (summary["samples"], len(summary["rejected"])))
    print("lambda_max %.4f" % summary["lambda_max"])
    print("loss first/last %.6f / %.6f"
          % (summary["steps"][0]["loss"], summary["steps"][-1]["loss"]))
    print("grad norm first/last %.6f / %.6f"
          % (summary["steps"][0]["grad_norm"], summary["steps"][-1]["grad_norm"]))
    print("side branch moved %.6f (L2)" % summary["side_param_delta_l2"])
    print("base unchanged: %s (%.6f -> %.6f)"
          % (summary["base_unchanged"], summary["base_fingerprint_before"],
             summary["base_fingerprint_after"]))
    print("side branch saved to", summary["side_branch"])
    print(json.dumps({"parameter_counts": summary["parameter_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
