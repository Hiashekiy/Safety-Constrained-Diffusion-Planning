"""Local visualisation of a Gauge sample: a few convex regions, their centres, the labelled trajectory.

One sample is a 160-point trajectory window, 80 Neural-IRIS convex regions built on
that window's stations and the 79 intersections between neighbours.  This script
draws one sample as three panels:

  (a) the whole 10 x 10 m map: every region of the window faintly filled (the
      safe tube around the path), the full dataset trajectory, the 160-point
      window and the 80 stations;
  (b) a zoom on consecutive regions A_i .. A_{i+count-1}: each one filled and
      outlined, its two-stage Chebyshev centre and the circle of radius r*.  Adjacent
      stations often sit in one open pocket, so their centres can nearly coincide;
      each centre therefore carries its own label;
  (c) one region at large scale: its halfspace boundaries, the inscribed circle,
      the centre, the station that seeded it and the overlap region O_i it shares
      with its successor.

All geometry is drawn in the [0, 10] m map frame the occupancy grid uses; the
dataset trajectory is stored in [-5, 5] m and is shifted by 5 m for plotting.

    & $py scripts\visualise_regions.py --maps 200:3,225:1 --count 6 --out outputs\regions
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safety_diffusion.data import MazeDataset
from safety_diffusion.data.gauge_dataset import build_gauge_sample
from safety_diffusion.geometry.halfspaces import halfspaces_from_vertices, vertices_from_halfspaces
from safety_diffusion.sampling import NeuralIRISAdapter

RESOLUTION_M = 0.1
MAP_SIZE_M = 10.0


def to_metres(points: np.ndarray) -> np.ndarray:
    return (np.asarray(points, dtype=np.float64) + 1.0) * 0.5 * MAP_SIZE_M


def region_polygon_m(sample, index: int) -> np.ndarray:
    keep = np.asarray(sample.mask[index], dtype=bool)
    return to_metres(vertices_from_halfspaces(sample.A[index][keep], sample.bias[index][keep],
                                              sample.centre[index]))


def polygon_area(vertices: np.ndarray) -> float:
    x, y = vertices[:, 0], vertices[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def region_stats(sample, index: int) -> dict:
    """Area, inscribed radius and boundary offsets of one region, in metres."""
    keep = np.asarray(sample.mask[index], dtype=bool)
    verts = region_polygon_m(sample, index)
    offsets = 0.5 * MAP_SIZE_M * (sample.bias[index][keep] - sample.A[index][keep] @ sample.centre[index])
    centre = to_metres(sample.centre[index])
    station = np.asarray(sample.stations_m[index // 2], dtype=np.float64) + 0.5 * MAP_SIZE_M
    return {
        "index": int(index),
        "kind": sample.kinds[index],
        "area_m2": polygon_area(verts),
        "radius_m": float(offsets.min()),
        "offset_min_m": float(offsets.min()),
        "offset_max_m": float(offsets.max()),
        "edges": int(keep.sum()),
        "centre": centre.tolist(),
        "station": station.tolist(),
        "centre_station_m": float(np.linalg.norm(centre - station)),
    }


def wall_overlap_stats(sample) -> dict:
    """Area each region shares with blocked cells, over the whole window."""
    from shapely.geometry import Polygon, box

    blocked = np.asarray(sample.blocked)
    height, width = blocked.shape
    overlaps = []
    for index in range(len(sample.kinds)):
        try:
            poly = Polygon(region_polygon_m(sample, index))
        except Exception:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        area = 0.0
        minx, miny, maxx, maxy = poly.bounds
        cols = (max(int(minx / RESOLUTION_M) - 1, 0), min(int(maxx / RESOLUTION_M) + 1, width - 1))
        rows = (max(int(miny / RESOLUTION_M) - 1, 0), min(int(maxy / RESOLUTION_M) + 1, height - 1))
        for row in range(rows[0], rows[1] + 1):
            for col in range(cols[0], cols[1] + 1):
                if blocked[row, col] <= 0:
                    continue
                cell = box(col * RESOLUTION_M, row * RESOLUTION_M,
                           (col + 1) * RESOLUTION_M, (row + 1) * RESOLUTION_M)
                if poly.intersects(cell):
                    area += poly.intersection(cell).area
        overlaps.append(area)
    values = np.asarray(overlaps, dtype=np.float64)
    return {
        "regions": int(values.size),
        "touching": int((values > 0).sum()),
        "real_overlap": int((values > 1e-6).sum()),
        "median_m2": float(np.median(values)) if values.size else 0.0,
        "max_m2": float(values.max()) if values.size else 0.0,
        "sum_m2": float(values.sum()),
    }


def draw_halfspace_lines(ax, verts_m: np.ndarray, xlim, ylim, colour, lw: float = 0.7, alpha: float = 0.5) -> None:
    A, bias = halfspaces_from_vertices(verts_m)
    for a, b in zip(A, bias):
        if abs(a[1]) > 1e-9:
            xs = np.array([xlim[0], xlim[1]])
            ys = (b - a[0] * xs) / a[1]
        else:
            xs = np.full(2, b / a[0])
            ys = np.array([ylim[0], ylim[1]])
        ax.plot(xs, ys, ls="--", lw=lw, color=colour, alpha=alpha, zorder=1)


def plot_sample(path: Path, sample, full_traj_m: np.ndarray, span, count: int, detail_index) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, Polygon as MplPolygon, Rectangle

    n_stations = len(sample.stations_m)
    stations = np.asarray(sample.stations_m, dtype=np.float64) + 0.5 * MAP_SIZE_M
    gt = to_metres(sample.gt_trajectory)
    extent = [0.0, MAP_SIZE_M, 0.0, MAP_SIZE_M]

    if span is not None:
        lo, hi = int(span[0]), int(span[1])
    else:
        lo = int(round(0.30 * n_stations))
        hi = int(round(0.80 * n_stations))
    hi = max(hi, lo + 1)
    station_indices = list(range(lo, min(min(hi, n_stations), lo + max(int(count), 1))))
    region_indices = [2 * i for i in station_indices]          # A_i sits at even slots
    if detail_index is None:
        detail_index = region_indices[len(region_indices) // 2]

    polygons = {i: region_polygon_m(sample, i) for i in region_indices}
    all_verts = np.vstack(list(polygons.values()))
    pad = 0.22
    xlim_b = [max(extent[0], float(all_verts[:, 0].min()) - pad), min(extent[1], float(all_verts[:, 0].max()) + pad)]
    ylim_b = [max(extent[2], float(all_verts[:, 1].min()) - pad), min(extent[3], float(all_verts[:, 1].max()) + pad)]

    fig = plt.figure(figsize=(17.2, 6.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.45, 0.95], wspace=0.2)

    # (a) whole map with every region of the window ------------------------
    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent, interpolation="nearest")
    for index in range(len(sample.kinds)):
        if sample.kinds[index].startswith("copied"):
            continue
        try:
            ax.add_patch(MplPolygon(region_polygon_m(sample, index), closed=True, facecolor="tab:green",
                                    alpha=0.055, edgecolor="none", zorder=1))
        except Exception:
            continue
    ax.plot(full_traj_m[:, 0], full_traj_m[:, 1], "-", color="0.55", lw=0.9, label="dataset trajectory")
    ax.plot(gt[:, 0], gt[:, 1], "-", color="tab:blue", lw=2.0, label="GT window (160 points)")
    ax.plot(stations[:, 0], stations[:, 1], ".", ms=2.5, color="tab:orange", label="80 stations")
    ax.add_patch(MplPolygon(np.zeros((0, 2)), closed=True, facecolor="tab:green", alpha=0.35,
                            edgecolor="none", label="160 regions of the window"))
    orig_centres = np.asarray([to_metres(sample.centre[i]) for i in range(0, len(sample.kinds), 2)])
    ax.plot(orig_centres[:, 0], orig_centres[:, 1], "-o", ms=1.8, lw=0.9, color="tab:purple",
            alpha=0.75, label="region-centre sequence (80)")
    ax.add_patch(Rectangle((xlim_b[0], ylim_b[0]), xlim_b[1] - xlim_b[0], ylim_b[1] - ylim_b[0],
                           facecolor="none", edgecolor="tab:red", lw=1.4, ls="--", label="panel (b)"))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_title("(a) map, trajectory and the 160-region safe set", fontsize=10)
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)

    # (b) a few regions spread along the path -----------------------------
    ax = fig.add_subplot(grid[0, 1])
    ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent, interpolation="nearest")
    in_view = (stations[:, 0] >= xlim_b[0]) & (stations[:, 0] <= xlim_b[1]) & \
              (stations[:, 1] >= ylim_b[0]) & (stations[:, 1] <= ylim_b[1])
    ax.plot(stations[in_view, 0], stations[in_view, 1], ".", ms=4.0, color="tab:orange",
            mec="white", mew=0.4, zorder=3)
    colours = plt.cm.viridis(np.linspace(0.05, 0.82, len(region_indices)))
    handles = []
    centre_seq = []
    for colour, index in zip(colours, region_indices):
        verts = polygons[index]
        ax.add_patch(MplPolygon(verts, closed=True, facecolor=colour, alpha=0.10,
                                edgecolor=colour, lw=1.5, zorder=2))
        stats = region_stats(sample, index)
        centre = np.asarray(stats["centre"])
        ax.add_patch(Circle(centre, stats["radius_m"], facecolor="none", edgecolor=colour,
                            lw=0.7, ls=":", alpha=0.6, zorder=3))
        ax.plot(centre[0], centre[1], "o", ms=6.5, color=colour, mec="white", mew=0.8, zorder=4)
        angle = np.deg2rad(90.0 - 360.0 * len(handles) / max(len(region_indices), 1))
        centre_seq.append(centre)
        radius = 0.30 if len(centre_seq) % 2 else 0.48
        ax.annotate("%d: $A_{%d}$" % (len(centre_seq), index + 1), xy=(centre[0], centre[1]),
                    xytext=(centre[0] + radius * np.cos(angle), centre[1] + radius * np.sin(angle)),
                    fontsize=8.0, color=colour, ha="center", va="center", zorder=6)
        handles.append(Line2D([], [], color=colour, lw=1.6, marker="o", ms=4,
                              label="$A_{%d}$  %.2f m$^2$  $r^*$=%.2f m" % (index + 1, stats["area_m2"], stats["radius_m"])))
    seq = np.asarray(centre_seq)
    ax.plot(seq[:, 0], seq[:, 1], "-", color="0.10", lw=2.0, alpha=0.9, zorder=5)
    for start, end in zip(seq[:-1], seq[1:]):
        if np.linalg.norm(end - start) < 1e-3:
            continue
        ax.annotate("", xy=end, xytext=start, zorder=7,
                    arrowprops=dict(arrowstyle="-|>", color="0.10", lw=1.4, shrinkA=0, shrinkB=7,
                                    mutation_scale=9))
    ax.plot(gt[:, 0], gt[:, 1], "-", color="tab:blue", lw=1.7, alpha=0.95, zorder=5, label="GT trajectory")
    ax.set_xlim(*xlim_b)
    ax.set_ylim(*ylim_b)
    ax.set_aspect("equal")
    ax.set_title("(b) consecutive regions $A_{%d}$..$A_{%d}$ for stations %d..%d"
                 % (region_indices[0] + 1, region_indices[-1] + 1,
                    station_indices[0], station_indices[-1]), fontsize=10)
    ax.legend(handles=handles + [Line2D([], [], color="0.10", lw=1.4, marker=">", ms=4,
                                       label="centre sequence $c_i$"),
                                 Line2D([], [], color="tab:blue", lw=1.7, label="GT trajectory"),
                                 Line2D([], [], color="tab:orange", marker=".", ls="none", label="stations")],
              loc="upper center", bbox_to_anchor=(0.5, -0.055), ncol=3, fontsize=7.2,
              frameon=False, handlelength=1.4, columnspacing=1.2, labelspacing=0.3)

    # (c) one region in detail -------------------------------------------
    ax = fig.add_subplot(grid[0, 2])
    verts = region_polygon_m(sample, detail_index)
    stats = region_stats(sample, detail_index)
    span_c = 0.30
    xlim_c = [max(extent[0], verts[:, 0].min() - span_c), min(extent[1], verts[:, 0].max() + span_c)]
    ylim_c = [max(extent[2], verts[:, 1].min() - span_c), min(extent[3], verts[:, 1].max() + span_c)]
    ax.imshow(sample.blocked, origin="lower", cmap="gray_r", extent=extent, interpolation="nearest")
    draw_halfspace_lines(ax, verts, xlim_c, ylim_c, "0.3", lw=0.7, alpha=0.45)
    ax.add_patch(MplPolygon(verts, closed=True, facecolor="tab:green", alpha=0.16,
                            edgecolor="tab:green", lw=1.9, zorder=2))
    neighbour = None
    if detail_index + 1 < len(sample.kinds) and sample.kinds[detail_index + 1] == "overlap":
        neighbour = detail_index + 1
        overlap_verts = region_polygon_m(sample, neighbour)
        ax.add_patch(MplPolygon(overlap_verts, closed=True, facecolor="tab:orange", alpha=0.12,
                                edgecolor="tab:orange", lw=1.1, ls="-.", zorder=2))
        ov_centre = overlap_verts.mean(axis=0)
        ax.annotate("$O_{%d}$" % (neighbour + 1), ov_centre, fontsize=8, color="tab:orange",
                    ha="center", va="center", zorder=6)
    centre = np.asarray(stats["centre"])
    ax.add_patch(Circle(centre, stats["radius_m"], facecolor="none", edgecolor="tab:red", lw=1.4, ls="--", zorder=4))
    ax.plot(centre[0], centre[1], "X", ms=9, color="tab:red", mec="white", mew=0.8, zorder=6,
            label="$A_{%d}$ centre, $r^*$=%.2f m" % (detail_index + 1, stats["radius_m"]))
    ax.plot(stats["station"][0], stats["station"][1], "^", ms=9, color="tab:orange", mec="k", mew=0.5,
            zorder=6, label="$s_{%d}$ seed station" % (detail_index // 2))
    ax.annotate("", xy=centre, xytext=stats["station"], zorder=5,
                arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.1, shrinkA=4, shrinkB=6))
    ax.text(0.5 * (centre[0] + stats["station"][0]) + 0.04, 0.5 * (centre[1] + stats["station"][1]) + 0.04,
            "%.2f m" % stats["centre_station_m"], fontsize=7, color="tab:red", zorder=6)
    ax.plot(gt[:, 0], gt[:, 1], "-", color="tab:blue", lw=1.4, alpha=0.9, zorder=5, label="GT trajectory")
    ax.set_xlim(*xlim_c)
    ax.set_ylim(*ylim_c)
    ax.set_aspect("equal")
    ax.set_title("(c) $A_{%d}$: %d edges, %.2f m$^2$, offsets %.2f-%.2f m"
                 % (detail_index + 1, stats["edges"], stats["area_m2"],
                    stats["offset_min_m"], stats["offset_max_m"]), fontsize=10)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.92)

    fig.suptitle("maze_%s traj_%d  map_used %d (%s)  window %d..%d  GT gauge max %.3f  centre rule %s"
                 % ("?" if sample.diagnostics.get("map_in_name") is None else sample.diagnostics["map_in_name"],
                    sample.diagnostics.get("traj_index", -1),
                    sample.diagnostics.get("map_used", -1), sample.diagnostics.get("pairing_status", "?"),
                    sample.diagnostics.get("window_start", 0),
                    sample.diagnostics.get("window_start", 0) + 160,
                    sample.diagnostics.get("gt_gauge_max", float("nan")),
                    sample.diagnostics.get("centre_rule", "?")), fontsize=11)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.89, bottom=0.145, wspace=0.19)
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + ".tmp.png")
    fig.savefig(staging, dpi=140)
    plt.close(fig)
    staging.replace(path)

    return {
        "figure": str(path),
        "regions": [region_stats(sample, i) for i in region_indices],
        "detail": stats,
        "sample": {k: sample.diagnostics[k] for k in
                   ("map_used", "pairing_status", "centre_rule", "chebyshev_radius_median",
                    "stage2_moved", "original_area_median", "overlap_area_median",
                    "overlap_area_min", "min_offset", "gt_gauge_max", "gt_invalid_regions",
                    "window_arc_length_m")},
        "sample_valid": bool(sample.sample_valid),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", type=str, default="200:3,225:1",
                        help="comma separated map:traj pairs from the pairing table")
    parser.add_argument("--span", type=str, default=None,
                        help="station index range lo,hi; default: stations 24..64")
    parser.add_argument("--count", type=int, default=6,
                        help="number of consecutive regions drawn in panel (b)")
    parser.add_argument("--detail", type=int, default=None, help="region index drawn in panel (c)")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "regions")
    args = parser.parse_args()

    span = None
    if args.span:
        lo, hi = [int(v) for v in args.span.split(",")]
        span = (lo, hi)

    dataset = MazeDataset()
    adapter = NeuralIRISAdapter(crop_m=2.0, patch_size=128, device=args.device)
    report = {"samples": [], "skipped": []}
    for spec in args.maps.split(","):
        if not spec.strip():
            continue
        mid, _, traj = spec.partition(":")
        mid, traj = int(mid), int(traj or 0)
        try:
            sample = build_gauge_sample(mid, traj, dataset=dataset, adapter=adapter, device=args.device)
        except Exception as exc:
            report["skipped"].append({"mid": mid, "traj": traj, "reason": "%s: %s" % (type(exc).__name__, exc)})
            print("maze_%d traj_%d skipped: %s: %s" % (mid, traj, type(exc).__name__, exc), flush=True)
            continue
        sample.diagnostics["map_in_name"] = mid
        sample.diagnostics["traj_index"] = traj
        full_traj = dataset.trajectory(mid, traj) + 0.5 * MAP_SIZE_M
        path = args.out / ("maze_%d_traj_%d.png" % (mid, traj))
        entry = plot_sample(path, sample, full_traj, span, args.count, args.detail)
        entry.update({"mid": mid, "traj": traj})
        entry["wall_overlap"] = wall_overlap_stats(sample)
        report["samples"].append(entry)
        print("maze_%d traj_%d -> %s  (valid=%s, %d regions drawn, detail A_%d area %.2f m^2, r*=%.2f m)"
              % (mid, traj, path, sample.sample_valid, len(entry["regions"]),
                 entry["detail"]["index"] + 1, entry["detail"]["area_m2"], entry["detail"]["radius_m"]), flush=True)
        walls = entry["wall_overlap"]
        print("   walls: %d/%d regions share area with blocked cells, median %.4f m^2, max %.4f m^2, sum %.4f m^2"
              % (walls["real_overlap"], walls["regions"], walls["median_m2"], walls["max_m2"], walls["sum_m2"]),
              flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", args.out / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
