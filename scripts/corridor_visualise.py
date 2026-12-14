"""Figures for the 2D FIRI safe corridor (plan section 10.4).

Three figures, all from the production code path:

* ``corridor.png``  the 160 assembled pieces over the occupancy grid, coloured by
  kind, with the dataset trajectory and the stations;
* ``bridge.png``    one adjacent pair that needs FIRI: obstacles, both local
  regions, the anchor polygons, the seed hull and the FIRI polytope with its
  inscribed ellipse;
* ``failure.png``   the same view for a pair whose bridge is refused, annotated
  with the failure code.

    python scripts/corridor_visualise.py --out out/corridor/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safety_diffusion.corridor import (DEFAULT_CONFIG, build_anchor_seed,  # noqa: E402
                                       build_corridor, make_local_region)
from safety_diffusion.corridor.corridor import _bridge, _Obstacles  # noqa: E402
from safety_diffusion.corridor.config import CorridorError  # noqa: E402
from safety_diffusion.corridor.geometry2d import segment_hits_polygon  # noqa: E402
from safety_diffusion.data.maze_dataset import MazeDataset  # noqa: E402
from safety_diffusion.sampling.neural_iris_adapter import NeuralIRISAdapter  # noqa: E402
from safety_diffusion.sampling.regions import MAP_SIZE_M, regions_from_guide_detailed  # noqa: E402

RESOLUTION_M = 0.1
KIND_COLOURS = {"original": "#1f77b4", "overlap": "#2ca02c", "bridge": "#d62728",
                "terminal_copy": "#9467bd"}


def _polygon(ax, vertices, **kwargs):
    points = np.asarray(vertices, dtype=np.float64)
    patch = plt.Polygon(points, closed=True, **kwargs)
    ax.add_patch(patch)
    return patch


def _frame(ax, blocked):
    extent = [0.0, blocked.shape[1] * RESOLUTION_M, 0.0, blocked.shape[0] * RESOLUTION_M]
    ax.imshow(blocked, cmap="Greys", origin="lower", extent=extent, alpha=0.65,
              interpolation="nearest", zorder=0)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def local_regions(dataset: MazeDataset, adapter: NeuralIRISAdapter, mid: int, k: int,
                  stride: int = 1, config=DEFAULT_CONFIG):
    blocked, trajectory, _ = dataset.sample(mid, k)
    _, stations, iris_regions = regions_from_guide_detailed(
        trajectory, blocked, adapter, on_invalid="raise")
    stations = stations + 0.5 * MAP_SIZE_M
    keep = list(range(0, len(iris_regions), stride))
    regions = [make_local_region(iris_regions[index].A, iris_regions[index].bias,
                                 station=stations[index], index=position, config=config)
               for position, index in enumerate(keep)]
    return blocked, trajectory, stations[keep], regions


def figure_corridor(dataset, adapter, mid, k, path, config=DEFAULT_CONFIG):
    blocked, trajectory, stations, regions = local_regions(dataset, adapter, mid, k, 1, config)
    result = build_corridor(regions, blocked=blocked, config=config, resolution_m=RESOLUTION_M)
    figure, ax = plt.subplots(figsize=(8.0, 8.0))
    _frame(ax, blocked)
    for piece in result.pieces:
        colour = KIND_COLOURS.get(piece.kind, "#7f7f7f")
        _polygon(ax, piece.vertices, facecolor=colour, edgecolor=colour, alpha=0.14,
                 linewidth=0.6, zorder=2)
    stations = np.asarray(stations)
    ax.plot(stations[:, 0], stations[:, 1], color="#ff7f0e", linewidth=1.2, zorder=3,
            label="stations")
    ax.plot(np.asarray(trajectory)[:, 0], np.asarray(trajectory)[:, 1], color="black",
            linewidth=0.8, linestyle="--", zorder=3)
    handles = [plt.Line2D([], [], color=colour, linewidth=6, alpha=0.5, label=kind)
               for kind, colour in KIND_COLOURS.items() if kind != "terminal_copy"]
    handles.append(plt.Line2D([], [], color="black", linestyle="--", label="guide"))
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    ax.set_title(f"{len(result.pieces)} corridor pieces, {result.bridge_pairs} FIRI bridges, "
                 f"map {mid} trajectory {k}")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return result


def figure_pair(dataset, adapter, mid, k, pair_index, path, stride=1, config=DEFAULT_CONFIG):
    blocked, trajectory, stations, regions = local_regions(dataset, adapter, mid, k, stride, config)
    first, second = regions[pair_index], regions[pair_index + 1]
    obstacles = _Obstacles(blocked, RESOLUTION_M, config.collision_clearance)
    figure, ax = plt.subplots(figsize=(7.0, 7.0))
    _frame(ax, blocked)
    for region in (first, second):
        _polygon(ax, region.vertices, facecolor="#1f77b4", edgecolor="#1f77b4", alpha=0.10,
                 linewidth=1.0, zorder=2)
    seed = None
    outcome = None
    crossings = None
    try:
        seed = build_anchor_seed(first, second, config)
        for polygon in seed.polygons:
            _polygon(ax, polygon, facecolor="none", edgecolor="#ff7f0e", linewidth=1.5,
                     linestyle=":", zorder=4)
        _polygon(ax, seed.hull, facecolor="none", edgecolor="#ff7f0e", linewidth=1.4,
                 zorder=4)
        anchors = [np.asarray(polygon, dtype=float).mean(axis=0) for polygon in seed.polygons]
        ax.plot([anchors[0][0], anchors[1][0]], [anchors[0][1], anchors[1][1]],
                color="#ff7f0e", linewidth=1.0, zorder=4)
        crossings = int(sum(segment_hits_polygon(anchors[0], anchors[1], rect)
                            for rect in obstacles.raw))
        outcome = _bridge(first, second, obstacles, config)[0]
    except CorridorError as error:
        outcome = error
    if isinstance(outcome, CorridorError):
        ax.text(0.02, 0.02, f"{outcome.code}: {outcome.message}\n"
                            f"the segment between the two anchors crosses "
                            f"{crossings} wall cells",
                transform=ax.transAxes, fontsize=8, color="#d62728", va="bottom")
        ax.set_title(f"pair {pair_index} refused, map {mid} trajectory {k}")
    else:
        _polygon(ax, outcome.vertices, facecolor="#d62728", edgecolor="#d62728", alpha=0.18,
                 linewidth=1.2, zorder=3)
        ellipse = outcome.ellipse.vertices(128)
        ax.plot(ellipse[:, 0], ellipse[:, 1], color="#d62728", linewidth=1.0, zorder=5)
        ax.set_title(f"pair {pair_index} bridged, {outcome.planes_added} planes, "
                     f"{outcome.iterations} iterations")
    handles = [plt.Line2D([], [], color="#1f77b4", linewidth=6, alpha=0.4, label="local regions"),
               plt.Line2D([], [], color="#ff7f0e", linestyle=":", label="anchors and seed hull"),
               plt.Line2D([], [], color="#d62728", linewidth=6, alpha=0.3, label="FIRI polytope")]
    ax.legend(handles=handles, loc="upper right", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return outcome, seed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/corridor/figures"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    dataset, adapter = MazeDataset(), NeuralIRISAdapter()
    result = figure_corridor(dataset, adapter, 201, 0, args.out / "corridor.png")
    print("corridor.png", len(result.pieces), "pieces", result.bridge_pairs, "bridges")
    outcome, _ = figure_pair(dataset, adapter, 235, 0, 0, args.out / "bridge.png", stride=17)
    print("bridge.png", outcome)
    outcome, _ = figure_pair(dataset, adapter, 235, 0, 1, args.out / "failure.png", stride=18)
    print("failure.png", outcome)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
