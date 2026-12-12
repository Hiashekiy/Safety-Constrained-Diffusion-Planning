
"""Draw one validated MPCC run: corridor, model path, flown path, commands.

    python scripts/plot_mpcc_tracking.py --plan-dir outputs/plan_smoke \
        --map data/data_20230908-113959_10k_maps_100_traj/maze_occu_200.png \
        --cruise-speed 0.4 --accel-max 1.2 --out outputs/mpcc_validation/tracking_map.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "packages/gauge_planner"))

from validate_mpcc import load_corridor, run, corridor_polygon  # noqa: E402

SMOOTH = dict(weight_contour=1.0, weight_lag=8.0, weight_speed=0.3, weight_accel=0.5,
              weight_jerk=0.2, weight_progress=0.1, weight_margin=1.0, margin_soft_m=0.55,
              terminal_scale=10.0, jerk_max=20.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--map", type=Path, default=None, help="occupancy PNG for the background")
    parser.add_argument("--map-resolution", type=float, default=0.1)
    parser.add_argument("--map-origin", type=float, nargs=2, default=(-5.0, -5.0))
    parser.add_argument("--cruise-speed", type=float, default=0.4)
    parser.add_argument("--accel-max", type=float, default=1.2)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--blend", type=float, default=1.0)
    parser.add_argument("--zoom", type=float, nargs=4, default=None,
                        metavar=("XMIN", "XMAX", "YMIN", "YMAX"),
                        help="inset window; default is a square around the start point")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    result = run(args.plan_dir, cruise_speed=args.cruise_speed, rate=args.rate, tau=0.15,
                 horizon=args.horizon, max_steps=60000, plot=False,
                 accel_max=args.accel_max, blend=args.blend, overrides=SMOOTH,
                 return_trace=True)
    trace = result.pop("_trace")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(16, 6.4), dpi=140)
    grid = figure.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1, 1])
    ax = figure.add_subplot(grid[:, 0])

    if args.map is not None:
        from PIL import Image

        image = np.asarray(Image.open(args.map).convert("L"), dtype=np.float32)
        half = 0.5 * image.shape[0] * args.map_resolution
        extent = (args.map_origin[0], args.map_origin[0] + 2 * half,
                  args.map_origin[1], args.map_origin[1] + 2 * half)
        # the dataset stores row 0 at the lowest y, so the image must be drawn from below
        ax.imshow(image, cmap="Greys", vmin=0, vmax=255, extent=extent, interpolation="nearest",
                  origin="lower", alpha=0.85)

    blocked = None
    if args.map is not None:
        blocked = (image > 0).astype(np.uint8)
        rows = np.floor((trace["flown"][:, 1] - args.map_origin[1]) / args.map_resolution).astype(int)
        cols = np.floor((trace["flown"][:, 0] - args.map_origin[0]) / args.map_resolution).astype(int)
        inside = ((rows >= 0) & (rows < blocked.shape[0])
                  & (cols >= 0) & (cols < blocked.shape[1]))
        hits = int(blocked[rows[inside], cols[inside]].sum()) + int((~inside).sum())
        print("flown path cells on obstacles:", hits, "of", len(rows))

    corridor = trace["corridor"]
    if corridor is not None:
        arc, normals, biases = corridor
        for index in range(0, len(normals), 2):
            polygon = corridor_polygon(normals[index], biases[index])
            if polygon is None:
                continue
            ax.plot(np.append(polygon[:, 0], polygon[0, 0]), np.append(polygon[:, 1], polygon[0, 1]),
                    color="#1f77b4", lw=0.4, alpha=0.45)

    model = trace["model"]
    flown = trace["flown"]
    ax.plot(model[:, 0], model[:, 1], "--", color="#2ca02c", lw=1.5, label="model trajectory")
    ax.plot(flown[:, 0], flown[:, 1], "-", color="#d62728", lw=2.0, label="flown (MPCC)")
    ax.plot(model[0, 0], model[0, 1], "o", color="#2ca02c", ms=7, label="start")
    ax.plot(model[-1, 0], model[-1, 1], "*", color="#ff7f0e", ms=14, label="goal")
    ax.set_aspect("equal")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title(f"corridor and tracking, {len(flown)} steps, contour RMS "
                 f"{result['contour_rms_m']:.3f} m", fontsize=11)
    ax.legend(fontsize=9, loc="best")

    # inset: the same geometry at a readable zoom, so a wall overlap of a few
    # centimetres is distinguishable from a plotting error
    draw_inset = args.zoom is not None
    if draw_inset:
        xmin, xmax, ymin, ymax = args.zoom
    else:
        xmin = xmax = ymin = ymax = 0.0
    inset = ax.inset_axes([0.55, 0.50, 0.42, 0.42]) if draw_inset else None
    if inset is None:
        xmin = xmax = ymin = ymax = 0.0
    if inset is not None:
        inset.set_xlim(xmin, xmax)
        inset.set_ylim(ymin, ymax)
        if args.map is not None:
            inset.imshow(image, cmap="Greys", vmin=0, vmax=255, extent=extent,
                         interpolation="nearest", origin="lower", alpha=0.85)
        if corridor is not None:
            for index in range(0, len(normals), 1):
                polygon = corridor_polygon(normals[index], biases[index])
                if polygon is None:
                    continue
                inset.plot(np.append(polygon[:, 0], polygon[0, 0]),
                           np.append(polygon[:, 1], polygon[0, 1]),
                           color="#1f77b4", lw=0.6, alpha=0.6)
        inset.plot(model[:, 0], model[:, 1], "--", color="#2ca02c", lw=1.0)
        inset.plot(flown[:, 0], flown[:, 1], "-", color="#d62728", lw=1.6)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("zoom: corridor against walls", fontsize=8)
        for spine in inset.spines.values():
            spine.set_edgecolor("#444444")

    seconds = np.arange(len(flown)) * trace["dt"]
    ax1 = figure.add_subplot(grid[0, 1])
    ax1.plot(seconds, trace["contour"], color="#d62728", lw=1.4, label="contour error / m")
    ax1.plot(seconds, trace["lag"], color="#9467bd", lw=1.2, label="lag error / m")
    ax1.plot(seconds, trace["speed"], color="#1f77b4", lw=1.4, label="speed / (m/s)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax1.set_xlabel("time / s")
    ax1.set_title("tracking and speed", fontsize=10)

    ax2 = figure.add_subplot(grid[1, 1])
    accel = np.linalg.norm(trace["accel"], axis=1) if len(trace["accel"]) else np.zeros(0)
    jerk = np.linalg.norm(trace["jerk"], axis=1) if len(trace["jerk"]) else np.zeros(0)
    ax2.plot(seconds[:len(accel)], accel, color="#ff7f0e", lw=1.4, label="|a| / (m/s^2)")
    ax2.plot(seconds[:len(jerk)], jerk, color="#8c564b", lw=1.2, label="|jerk| / (m/s^3)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    ax2.set_xlabel("time / s")
    ax2.set_title("commands: acceleration and jerk", fontsize=10)

    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out)
    plt.close(figure)
    print(json.dumps({k: result[k] for k in ("path_length_m", "arrived", "flight_time_s",
                                             "contour_rms_m", "contour_max_m", "crease_rms_m",
                                             "accel_rms_ms2", "jerk_rms_ms3",
                                             "inside_tube_fraction", "solve_ms_mean")}, indent=2))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())