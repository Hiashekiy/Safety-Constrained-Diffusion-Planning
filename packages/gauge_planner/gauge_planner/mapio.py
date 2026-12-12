"""Occupancy maps, in the metric frame and the value convention the planner needs.

The dataset maps are 100x100 uint8 PNGs of occupancy cost (0 free, 100 wall) at
0.1 m per pixel over the world box [-5, 5]^2 m, with row index increasing with y.
`dipper.preprocess` owns the pixel-to-cost convention, so this module reuses its
`to_cost` and `scale_image` instead of re-deriving them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .paths import ensure_vendored_paths

ensure_vendored_paths()

from dipper.preprocess import scale_image, to_cost  # noqa: E402  (needs sys.path first)

BLOCKED_COST = 50.0
DEFAULT_RESOLUTION_M = 0.1
PIPELINE_M_PER_PX = 0.1
DEFAULT_ORIGIN_M = (-5.0, -5.0)
MAP_SPAN_M = 10.0
GRID_SIZE = 100


def _read_gray(path: str | Path) -> np.ndarray:
    """Single-channel pixels as float32; an RGB image is averaged over its channels."""
    try:
        import cv2  # type: ignore

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"cannot read image: {path}")
    except ImportError:  # pragma: no cover - opencv is optional
        from PIL import Image

        image = np.asarray(Image.open(path))
    if image.ndim == 3:
        image = image[..., :3].mean(axis=2)
    return np.asarray(image, dtype=np.float32)


def _resize_nearest(image: np.ndarray, size: int) -> np.ndarray:
    if image.shape[0] == size and image.shape[1] == size:
        return image
    rows = np.clip((np.arange(size) * image.shape[0] / size).astype(int), 0, image.shape[0] - 1)
    cols = np.clip((np.arange(size) * image.shape[1] / size).astype(int), 0, image.shape[1] - 1)
    return image[np.ix_(rows, cols)]


@dataclass
class OccupancyMap:
    """A square occupancy map plus the metric frame it lives in."""

    blocked: np.ndarray            # (H, W) uint8, 1 = obstacle, row index increases with y
    cost: np.ndarray               # (H, W) float32 in 0..100
    condition: np.ndarray          # (H, W, 3) float32, the network's conditioning image
    resolution_m: float = DEFAULT_RESOLUTION_M
    origin_m: Tuple[float, float] = DEFAULT_ORIGIN_M

    @property
    def height(self) -> int:
        return int(self.blocked.shape[0])

    @property
    def width(self) -> int:
        return int(self.blocked.shape[1])

    @property
    def span_m(self) -> float:
        return self.width * float(self.resolution_m)

    @property
    def scale(self) -> float:
        """Real metres per pipeline metre: 1.0 at 0.1 m/px, 10.0 at 1 m/px."""
        return float(self.resolution_m) / PIPELINE_M_PER_PX

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        x0, y0 = self.origin_m
        return x0, y0, x0 + self.span_m, y0 + self.span_m

    def cell_of(self, point_m: Sequence[float]) -> Tuple[int, int]:
        """(row, col) of the cell containing a world point, clipped to the map."""
        x, y = float(point_m[0]), float(point_m[1])
        col = int(np.floor((x - self.origin_m[0]) / self.resolution_m))
        row = int(np.floor((y - self.origin_m[1]) / self.resolution_m))
        return row, col

    def contains(self, point_m: Sequence[float], tol: float = 1e-9) -> bool:
        x0, y0, x1, y1 = self.bounds
        return bool(x0 - tol <= point_m[0] <= x1 + tol and y0 - tol <= point_m[1] <= y1 + tol)

    def is_free(self, point_m: Sequence[float]) -> bool:
        if not self.contains(point_m):
            return False
        row, col = self.cell_of(point_m)
        if not (0 <= row < self.height and 0 <= col < self.width):
            return False
        return bool(self.blocked[row, col] == 0)

    def cell_centre(self, row: int, col: int) -> np.ndarray:
        x = self.origin_m[0] + (col + 0.5) * self.resolution_m
        y = self.origin_m[1] + (row + 0.5) * self.resolution_m
        return np.array([x, y], dtype=np.float64)

    def nearest_free(self, point_m: Sequence[float], max_cells: int = 5) -> Tuple[Optional[np.ndarray], float]:
        """Closest free cell centre within `max_cells`, and its distance in metres."""
        if self.is_free(point_m):
            return np.asarray(point_m, dtype=np.float64), 0.0
        row, col = self.cell_of(point_m)
        best: Optional[Tuple[float, int, int]] = None
        for dr in range(-max_cells, max_cells + 1):
            for dc in range(-max_cells, max_cells + 1):
                r, c = row + dr, col + dc
                if not (0 <= r < self.height and 0 <= c < self.width):
                    continue
                if self.blocked[r, c] != 0:
                    continue
                distance = dr * dr + dc * dc
                if best is None or distance < best[0]:
                    best = (float(distance), r, c)
        if best is None:
            return None, float("inf")
        _, r, c = best
        centre = self.cell_centre(r, c)
        return centre, float(np.linalg.norm(centre - np.asarray(point_m, dtype=np.float64)))

    def summary(self) -> Dict[str, Any]:
        return {"height": self.height, "width": self.width,
                "resolution_m": self.resolution_m, "span_m": self.span_m,
                "origin_m": list(self.origin_m),
                "blocked_cells": int((self.blocked > 0).sum()),
                "free_fraction": round(float((self.blocked == 0).mean()), 4)}


def load_occupancy(source: Any, resolution_m: float = DEFAULT_RESOLUTION_M,
                   origin_m: Sequence[float] = DEFAULT_ORIGIN_M,
                   encoding: str = "auto", blocked_cost: float = BLOCKED_COST,
                   condition_scale: str = "raw",
                   size: Optional[int] = None) -> OccupancyMap:
    """Read a PNG/JPG/NPY file or an array into an `OccupancyMap`.

    `size` resamples the map to a square grid of that many cells; leave it None to
    keep the native size. Values above `blocked_cost` count as obstacles, which is
    how the training data defined walls.
    """
    if isinstance(source, (str, Path)):
        gray = _read_gray(source)
    else:
        gray = np.asarray(source)
        if gray.ndim == 3:
            gray = gray[..., :3].mean(axis=2)
        gray = gray.astype(np.float32)
    if gray.ndim != 2:
        raise ValueError(f"expected a 2D occupancy grid, got shape {gray.shape}")
    if size is not None:
        gray = _resize_nearest(gray, int(size))
    cost = to_cost(gray, encoding=encoding).astype(np.float32)
    condition = np.repeat(scale_image(cost, image_scale=condition_scale)[..., None], 3, axis=2)
    blocked = (cost >= float(blocked_cost)).astype(np.uint8)
    return OccupancyMap(blocked=blocked, cost=cost, condition=np.asarray(condition, dtype=np.float32),
                        resolution_m=float(resolution_m),
                        origin_m=(float(origin_m[0]), float(origin_m[1])))
