"""Figures for the reproduction: one plan, or a grid of seeds side by side."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .preprocess import MapSpec  # noqa: E402


def _to_pixels(points: np.ndarray, spec: MapSpec) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    rows = (points[:, 1] - spec.origin[1]) / spec.resolution
    cols = (points[:, 0] - spec.origin[0]) / spec.resolution
    return np.stack([cols, rows], axis=1)


def _free_image(cost_map: np.ndarray) -> np.ndarray:
    return 1.0 - np.asarray(cost_map, dtype=np.float32) / 100.0


def _decorate(ax, cost_map, spec, title):
    ax.imshow(_free_image(cost_map), cmap="gray", vmin=0.0, vmax=1.0, origin="upper")
    ax.set_xlim(-0.5, spec.size - 0.5)
    ax.set_ylim(spec.size - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)


def render_path(
    cost_map: np.ndarray,
    path_world: np.ndarray,
    spec: MapSpec = MapSpec(),
    out_path: str | Path | None = None,
    title: str | None = None,
    reference_paths: Optional[Iterable[np.ndarray]] = None,
    dpi: int = 150,
) -> Optional[Path]:
    """Draw a plan on the occupancy grid; returns the written file path if any."""
    fig, ax = plt.subplots(figsize=(5, 5))
    _decorate(ax, cost_map, spec, title)
    references = list(reference_paths or [])
    for ref in references:
        pix = _to_pixels(ref, spec)
        ax.plot(pix[:, 0], pix[:, 1], color="tab:blue", lw=1.0, alpha=0.55, label="dataset path")
    pix = _to_pixels(path_world, spec)
    ax.plot(pix[:, 0], pix[:, 1], color="tab:red", lw=1.6, label="sampled path")
    ax.scatter([pix[0, 0]], [pix[0, 1]], c="lime", edgecolors="black", linewidths=0.6, s=14, zorder=5, label="start")
    ax.scatter([pix[-1, 0]], [pix[-1, 1]], c="gold", edgecolors="black", linewidths=0.6, s=14, zorder=5, label="goal")
    if references:
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    if out_path is None:
        plt.close(fig)
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def render_grid(
    cost_map: np.ndarray,
    panels: Sequence[tuple],
    spec: MapSpec = MapSpec(),
    out_path: str | Path | None = None,
    ncols: int = 4,
    dpi: int = 130,
) -> Optional[Path]:
    """panels: sequence of (title, path_world)."""
    n = len(panels)
    if n == 0:
        raise ValueError("render_grid needs at least one panel")
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.6 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (title, path_world) in zip(axes.ravel(), panels):
        _decorate(ax, cost_map, spec, title)
        pix = _to_pixels(path_world, spec)
        ax.plot(pix[:, 0], pix[:, 1], color="tab:red", lw=1.3)
        ax.scatter([pix[0, 0]], [pix[0, 1]], c="lime", edgecolors="black", linewidths=0.5, s=10, zorder=5)
        ax.scatter([pix[-1, 0]], [pix[-1, 1]], c="gold", edgecolors="black", linewidths=0.5, s=10, zorder=5)
    fig.tight_layout()
    if out_path is None:
        plt.close(fig)
        return None
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
