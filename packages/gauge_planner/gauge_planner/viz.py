"""A one-page preview of a plan: map, corridor polygons, trajectory, endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np


def preview_plan(result: Any, path: str | Path, dpi: int = 140,
                 show_corridor: bool = True) -> Path:
    """Draw the occupancy map, the 160 corridor polygons and the planned trajectory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as PolygonPatch

    occupancy = result.occupancy
    x0, y0, x1, y1 = occupancy.bounds
    figure, axes = plt.subplots(figsize=(7.0, 7.0), dpi=dpi)
    axes.imshow(occupancy.cost, origin="lower", extent=(x0, x1, y0, y1),
                cmap="Greys", vmin=0.0, vmax=100.0, interpolation="nearest")
    if show_corridor:
        for region in result.corridor.regions:
            axes.add_patch(PolygonPatch(region.vertices_m, closed=True, fill=False,
                                        edgecolor="#1f77b4", linewidth=0.45, alpha=0.6))
    if len(result.guide_m):
        axes.plot(result.guide_m[:, 0], result.guide_m[:, 1], "--", color="#9467bd",
                  linewidth=1.0, label="guidance estimate")
    trajectory = np.asarray(result.trajectory_m, dtype=np.float64)
    axes.plot(trajectory[:, 0], trajectory[:, 1], "-", color="#d62728", linewidth=1.8,
              label="plan")
    axes.plot(trajectory[0, 0], trajectory[0, 1], "o", color="#2ca02c", markersize=6,
              label="start")
    axes.plot(trajectory[-1, 0], trajectory[-1, 1], "*", color="#ff7f0e", markersize=11,
              label="goal")
    axes.set_xlim(x0, x1)
    axes.set_ylim(y0, y1)
    axes.set_aspect("equal")
    axes.set_xlabel("x / m")
    axes.set_ylabel("y / m")
    title = (f"{result.config.get('model', '?')} · centre {result.config.get('centre_rule', '?')} · "
             f"inside {result.metrics.get('inside_fraction', 0.0):.2%} · "
             f"walls {result.metrics.get('wall_hits', 0)} · "
             f"{result.metrics.get('seconds', 0.0):.1f} s")
    axes.set_title(title, fontsize=9)
    axes.legend(loc="upper right", fontsize=7, framealpha=0.9)
    figure.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path
