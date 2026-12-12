"""Command line entry point: predict, train, evaluate, benchmark (contract section 7).

    python -m iris_region predict  --algorithm ray_center --dataset data/iris-dataset/splits/test_iris.npz --limit 8
    python -m iris_region train    --algorithm ray_center --config iris_region/ray_center/config.json
    python -m iris_region evaluate --algorithm free_center --split test
    python -m iris_region benchmark --algorithm ray_center --stations 80

train and evaluate are thin wrappers: train forwards to the algorithm's own train.py and
evaluate scores one split with the shared metrics in iris_region.common.metrics.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

from .accelerate import DEFAULT_RAY_WORKERS
from .common.metrics import METRIC_KEYS, evaluate_predictions, make_grid
from .predictor import ALGORITHMS, Predictor, load_config, load_predictor
from .region import RegionError

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _split_path(split):
    return os.path.join(_ROOT, "data", "iris-dataset", "splits", "%s_iris.npz" % split)


def _load_split(path, limit=None):
    if not os.path.isfile(path):
        raise RegionError("dataset not found: %s" % path)
    data = np.load(path)
    patches = np.asarray(data["patches"])
    labels = np.asarray(data["labels"], dtype=np.float32)
    if limit:
        patches = patches[: int(limit)]
        labels = labels[: int(limit)]
    return patches, labels


def cmd_predict(args):
    predictor = load_predictor(algorithm=args.algorithm, checkpoint=args.checkpoint,
                               device=args.device, batch_size=args.batch_size,
                               ray_workers=args.ray_workers)
    patches, _labels = _load_split(args.dataset, args.limit)
    started = time.perf_counter()
    regions = predictor.predict_regions(patches, batch_size=args.batch_size)
    elapsed = time.perf_counter() - started
    print("predictor: %s" % predictor.describe())
    print("patches: %d in %.3f s (%.1f patches/s)" % (len(patches), elapsed,
                                                      len(patches) / max(elapsed, 1e-9)))
    print("note: a patch dataset carries no metric resolution, so every length below "
          "is in cells (1 cell is reported as 1 m); use predict_trajectory for metres")
    for index, region in enumerate(regions):
        if args.json:
            import json

            print(json.dumps(region.as_dict()))
        else:
            print("  [%3d] %r" % (index, region))
    return 0


def cmd_train(args):
    if args.algorithm == "free_center":
        from .free_center import train as algorithm_train
    else:
        from .ray_center import train as algorithm_train
    config_path = args.config or os.path.join(_ROOT, "iris_region", args.algorithm, "config.json")
    return int(algorithm_train.main(["--config", config_path]) or 0)


def cmd_evaluate(args):
    split = args.split
    path = args.dataset or _split_path(split)
    patches, labels = _load_split(path, args.limit)
    predictor = load_predictor(algorithm=args.algorithm, checkpoint=args.checkpoint,
                               device=args.device, batch_size=args.batch_size)
    vectors = predictor.predict_vectors(patches, batch_size=args.batch_size)
    grid_x, grid_y = make_grid(128)
    metrics = evaluate_predictions(vectors, labels, patches, grid_x, grid_y)
    print("evaluate %s on %s (%d patches): %s" % (args.algorithm, os.path.basename(path),
                                                  len(patches), predictor.describe()))
    for key in METRIC_KEYS:
        print("  %-20s %10.4f" % (key, metrics[key]))
    return 0


def benchmark_map(size=320, spacing=40, wall=3, station_step=6):
    """A deterministic wall lattice plus free station positions, for timing only."""
    occupancy = np.zeros((size, size), dtype=np.uint8)
    for origin in range(20, size - wall, spacing):
        occupancy[origin:origin + wall, :] = 1
        occupancy[:, origin:origin + wall] = 1
    stations = []
    for row in range(wall, size - wall, station_step):
        for col in range(wall, size - wall, station_step):
            if occupancy[row, col] == 0:
                stations.append((col, row))
    return occupancy, np.asarray(stations, dtype=float) * 0.25


def cmd_benchmark(args):
    """Stations per second for the serial and the batched path, on CPU and on GPU.

    Two timings are reported for every case, because they answer different questions:

    * full: predict_trajectory end to end, i.e. patch extraction, the network, the
      half-space construction and the metres conversion. This is what a planner pays.
    * inference: predict_regions on patches extracted once, outside the timer. This
      isolates the network and the ray casting from the raster work.

    The cases isolate one switch at a time, so batch_size and ray_workers can be read off
    separately instead of only in combination.
    """
    from .accelerate import sample_trajectory_patches

    occupancy, positions = benchmark_map()
    if args.stations:
        positions = positions[: int(args.stations)]
    count = len(positions)
    print("benchmark map %dx%d, %d stations, resolution 0.25 m/cell, crop 2.0 m, device %s"
          % (occupancy.shape[0], occupancy.shape[1], count, args.device))

    batch = int(args.batch_size) if args.batch_size else count
    workers = int(args.ray_workers) if args.ray_workers else DEFAULT_RAY_WORKERS
    repeat = max(1, int(args.repeat))
    cases = [("serial (batch=1, workers=1)", 1, 1, None),
             ("batch=%d only" % batch, batch, 1, None),
             ("ray_workers=%d only" % workers, 1, workers, None),
             ("batch=%d + ray_workers=%d" % (batch, workers), batch, workers, None)]
    if str(args.device).split(":")[0] == "cuda":
        cases.append(("batch=%d workers=%d fp16" % (batch, workers), batch, workers, True))
        cases.append(("batch=%d workers=%d fp32" % (batch, workers), batch, workers, False))

    rows = []
    for name, batch_size, worker_count, half in cases:
        predictor = load_predictor(algorithm=args.algorithm, checkpoint=args.checkpoint,
                                   device=args.device, batch_size=batch_size,
                                   ray_workers=worker_count, half_precision=half)
        patches, _metres_per_cell = sample_trajectory_patches(occupancy, positions, 0.25,
                                                              2.0, predictor.patch_size)
        predictor.predict_trajectory(occupancy, positions, 0.25, 2.0, batch_size=batch_size)
        predictor.predict_regions(patches, batch_size=batch_size)

        started = time.perf_counter()
        regions = None
        for _ in range(repeat):
            regions = predictor.predict_trajectory(occupancy, positions, 0.25, 2.0,
                                                   batch_size=batch_size)
        full_seconds = (time.perf_counter() - started) / repeat

        started = time.perf_counter()
        for _ in range(repeat):
            predictor.predict_regions(patches, batch_size=batch_size)
        infer_seconds = (time.perf_counter() - started) / repeat

        areas = np.array([region.area_square_metres for region in regions])
        inside = float(np.mean([region.station_inside for region in regions]))
        rows.append((name, full_seconds, infer_seconds, float(areas.min()), inside))

    full_base = count / max(rows[0][1], 1e-9)
    infer_base = count / max(rows[0][2], 1e-9)
    print("%-30s %9s %11s %7s %9s %11s %7s %11s %7s"
          % ("case", "full s", "full st/s", "x", "infer s", "infer st/s", "x",
             "min area", "inside"))
    for name, full_seconds, infer_seconds, min_area, inside in rows:
        full_rate = count / max(full_seconds, 1e-9)
        infer_rate = count / max(infer_seconds, 1e-9)
        print("%-30s %9.4f %11.1f %6.2fx %9.4f %11.1f %6.2fx %11.5f %7.2f"
              % (name, full_seconds, full_rate, full_rate / full_base, infer_seconds,
                 infer_rate, infer_rate / infer_base, min_area, inside))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m iris_region",
                                     description="iris_region: convex safe regions")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(sub_parser):
        sub_parser.add_argument("--algorithm", required=True, choices=list(ALGORITHMS))
        sub_parser.add_argument("--checkpoint", default=None)
        sub_parser.add_argument("--device", default="cpu")
        sub_parser.add_argument("--batch-size", type=int, default=None)
        sub_parser.add_argument("--ray-workers", type=int, default=None)

    predict = sub.add_parser("predict", help="predict regions for a dataset split")
    common(predict)
    predict.add_argument("--dataset", required=True)
    predict.add_argument("--limit", type=int, default=8)
    predict.add_argument("--json", action="store_true")
    predict.set_defaults(func=cmd_predict)

    train = sub.add_parser("train", help="forward to the algorithm's own train.py")
    train.add_argument("--algorithm", required=True, choices=list(ALGORITHMS))
    train.add_argument("--config", default=None)
    train.set_defaults(func=cmd_train)

    evaluate = sub.add_parser("evaluate", help="score one split with the shared metrics")
    common(evaluate)
    evaluate.add_argument("--split", default="test", choices=["train", "val", "test"])
    evaluate.add_argument("--dataset", default=None)
    evaluate.add_argument("--limit", type=int, default=None)
    evaluate.set_defaults(func=cmd_evaluate)

    benchmark = sub.add_parser("benchmark", help="stations/s for serial vs batched")
    common(benchmark)
    benchmark.add_argument("--stations", type=int, default=80)
    benchmark.add_argument("--repeat", type=int, default=1)
    benchmark.set_defaults(func=cmd_benchmark)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except RegionError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
