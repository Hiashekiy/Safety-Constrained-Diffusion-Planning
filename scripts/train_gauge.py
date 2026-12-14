"""Formal training run of the Gauge side branch.

    & $py scripts\train_gauge.py --limit 16 --steps 20 --batch-size 4
    & $py scripts\train_gauge.py --cache-dir outputs\sample_cache_160c --device cuda --epochs 100

Without `--cache-dir` the samples are built on the fly from the pairing table.
With it the samples are read lazily from disk, one mini-batch at a time.

Reports the noise MSE per step, the gradient norm of the side branch, how far
the side-branch parameters moved, and a checksum proving the frozen DiPPeR
weights did not change.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.sampling import make_iris_adapter
from safety_diffusion.training import TrainConfig, train

CHECKPOINT = ROOT / "third_party/dipper/models/model_logg_epoch_5_batch_71999.pth"


def read_pairs(limit: int | None) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    with (ROOT / "data" / "traj_map_pairing.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            pairs.append((int(row["map_in_name"]), int(row["traj_index"])))
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=16, help="number of pairing rows to use")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help="train from the sample cache instead of building samples")
    parser.add_argument("--steps", type=int, default=20, help="optimiser steps when --epochs is unset")
    parser.add_argument("--epochs", type=int, default=None, help="full passes over the samples")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--smooth-mu", type=float, default=0.0,
                        help="weight of the decoded second-difference penalty")
    parser.add_argument("--off-label-prob", type=float, default=0.0,
                        help="fraction of steps trained from a displaced latent")
    parser.add_argument("--off-label-min-timestep", type=int, default=40)
    parser.add_argument("--train-scope", choices=("side", "base", "full"), default="side",
                        help="side: train the Polygon-FiLM branch (default); "
                             "base: ablation arm that trains the unfrozen base with no injection; "
                             "full: train base and side branch over the whole 100 -> 0 loop")
    parser.add_argument("--high-band-prob", type=float, default=0.0,
                        help="fraction of steps that train the guidance band (t 99..80, "
                             "unwarped); requires --train-scope full")
    parser.add_argument("--no-injection", action="store_true",
                        help="do not inject the polygon token; required with --train-scope base")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "gauge_train_small")
    args = parser.parse_args()

    config = TrainConfig(checkpoint=CHECKPOINT, output_dir=args.out,
                         pairs=() if args.cache_dir is not None else read_pairs(args.limit),
                         steps=args.steps, epochs=args.epochs,
                         batch_size=args.batch_size, learning_rate=args.lr,
                         device=args.device, seed=args.seed,
                         cache_dir=args.cache_dir, log_every=args.log_every,
                         smooth_mu=args.smooth_mu,
                         off_label_prob=args.off_label_prob,
                         off_label_min_timestep=args.off_label_min_timestep,
                         train_scope=args.train_scope,
                         injection=not args.no_injection,
                         high_band_prob=args.high_band_prob)

    if args.cache_dir is not None:
        summary = train(config)
    else:
        summary = train(config, dataset=MazeDataset(),
                        adapter=make_iris_adapter(crop_m=2.0, patch_size=128, device="cpu"))

    print("samples kept %d, rejected %d" % (summary["samples"], len(summary["rejected"])))
    print("device %s, epochs %s, steps %d (%d per epoch)"
          % (summary["device"], summary["epochs_requested"], summary["total_steps"],
             summary["steps_per_epoch"]))
    print("schedule %s" % json.dumps(summary["schedule"]))
    print("loss first/last %.6f / %.6f"
          % (summary["steps"][0]["loss"], summary["steps"][-1]["loss"]))
    if summary["smooth_mu"] > 0.0:
        smooths = [s["smooth_penalty"] for s in summary["steps"][:50]]
        print("smooth mu %.3f, penalty first 50 mean %.6f"
              % (summary["smooth_mu"], sum(smooths) / len(smooths)))
    print("grad norm first/last %.6f / %.6f"
          % (summary["steps"][0]["grad_norm"], summary["steps"][-1]["grad_norm"]))
    print("train scope %s, injection %s, high band prob %.2f"
          % (summary["train_scope"], summary["injection"], summary["high_band_prob"]))
    for name, value in summary["band_stats"].items():
        print("  band %-12s steps %6d  mean loss %s"
              % (name, value["steps"],
                 "n/a" if value["mean_loss"] is None else "%.6f" % value["mean_loss"]))
    print("trained parameters moved %.6f (L2)" % summary["trained_param_delta_l2"])
    print("base unchanged: %s (%.6f -> %.6f)"
          % (summary["base_unchanged"], summary["base_fingerprint_before"],
             summary["base_fingerprint_after"]))
    print("checkpoint saved to", summary["side_branch"] or summary["full_state"])
    print(json.dumps({"parameter_counts": summary["parameter_counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
