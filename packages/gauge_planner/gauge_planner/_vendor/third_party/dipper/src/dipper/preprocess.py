"""Occupancy-map decoding, coordinate frames and the normalisation of the paper.

Conventions recovered from the released data generator and training notebook:

  * The conditioning image is an "occupancy cost" image: 0 = free, 100 = wall.
    maze_occu_*.png is exactly the raw nav_msgs/OccupancyGrid data (0..100)
    written as uint8, and the training loader fed those values as float32
    without rescaling (notebook cell 1).
  * World frame is 10 m x 10 m, resolution 0.1 m/pixel, origin (-5, -5).
    Trajectories are stored as (2, T) in metres and normalised with the
    hard-coded stats min=-5, max=5.
  * Row index increases with y; the map is not vertically flipped on load.
    The published plots use the same convention, so the reproduction keeps it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np

try:  # opencv is the upstream loader; PIL is a fallback for odd PNGs
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None
    from PIL import Image

WORLD_MIN = -5.0
WORLD_MAX = 5.0
NORMALIZE_MIN = -5.0
NORMALIZE_MAX = 5.0

ENCODINGS = ("auto", "cost", "ros_map", "costmap_lethal")
IMAGE_SCALES = ("raw", "unit", "byte")


@dataclass(frozen=True)
class MapSpec:
    """Geometry of the planning canvas."""

    size: int = 100
    resolution: float = 0.1
    origin: Tuple[float, float] = (WORLD_MIN, WORLD_MIN)

    @property
    def span(self) -> float:
        return self.size * self.resolution

    def world_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """Metres -> (row, col) as floats, row increasing with y."""
        row = (y - self.origin[1]) / self.resolution
        col = (x - self.origin[0]) / self.resolution
        return row, col

    def pixel_to_world(self, row: float, col: float) -> Tuple[float, float]:
        x = self.origin[0] + col * self.resolution
        y = self.origin[1] + row * self.resolution
        return x, y


def _read_gray(path: str | Path) -> np.ndarray:
    if cv2 is not None:
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"cannot read image: {path}")
    else:  # pragma: no cover
        img = np.array(Image.open(path))
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    return np.asarray(img, dtype=np.float32)


def detect_encoding(gray: np.ndarray) -> str:
    """Value-range heuristic: 0..100 means cost, 0/255 means a ROS map image."""
    top = float(np.max(gray))
    if top > 150.0:
        return "ros_map"
    return "cost"


def to_cost(gray: np.ndarray, encoding: str = "auto") -> np.ndarray:
    """Convert pixels to occupancy cost in 0..100 (0 free, 100 wall)."""
    if encoding == "auto":
        encoding = detect_encoding(gray)
    if encoding not in ENCODINGS or encoding == "auto":
        raise ValueError(f"unknown map encoding {encoding!r}; expected one of {ENCODINGS}")
    if encoding == "ros_map":
        return np.clip((255.0 - gray) * (100.0 / 255.0), 0.0, 100.0)
    if encoding == "costmap_lethal":
        top = float(np.max(gray))
        scaled = gray * (100.0 / 255.0) if top > 100.0 else gray
        return np.where(scaled >= 99.5, 100.0, 0.0).astype(np.float32)
    top = float(np.max(gray))
    if top > 100.0:  # a 0..255 cost image, not the dataset convention
        return np.clip(gray * (100.0 / 255.0), 0.0, 100.0)
    return np.clip(gray, 0.0, 100.0)


def scale_image(cost: np.ndarray, image_scale: str = "raw") -> np.ndarray:
    """Turn 0..100 cost into the float range the network sees.

    raw  : 0..100, the value range of the training set (default, faithful)
    unit : 0..1, cost / 100
    byte : 0..0.39, cost / 255 - what the published inference cell fed the net
           (matplotlib.imread divides uint8 by 255)
    """
    if image_scale == "raw":
        return cost
    if image_scale == "unit":
        return cost / 100.0
    if image_scale == "byte":
        return cost / 255.0
    raise ValueError(f"unknown image scale {image_scale!r}; expected one of {IMAGE_SCALES}")


def _resize_nearest(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    if cv2 is not None:
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    from PIL import Image as _Image  # pragma: no cover
    return np.asarray(_Image.fromarray(img.astype(np.uint8)).resize((size, size), _Image.NEAREST), dtype=np.float32)


def load_map(
    path: str | Path,
    spec: MapSpec = MapSpec(),
    encoding: str = "auto",
    image_scale: str = "raw",
) -> np.ndarray:
    """Load an occupancy file and return (size, size, 3) float32 conditioning image."""
    gray = _resize_nearest(_read_gray(path), spec.size)
    cost = to_cost(gray, encoding)
    scaled = scale_image(cost, image_scale)
    return np.repeat(scaled[..., None], 3, axis=2).astype(np.float32)


def load_cost_map(path: str | Path, spec: MapSpec = MapSpec(), encoding: str = "auto") -> np.ndarray:
    """Same file, but kept as the 0..100 cost grid used for collision checks."""
    gray = _resize_nearest(_read_gray(path), spec.size)
    return to_cost(gray, encoding).astype(np.float32)


def world_to_normalized(points: np.ndarray) -> np.ndarray:
    """Metres -> [-1, 1] with the hard-coded stats of the paper."""
    points = np.asarray(points, dtype=np.float32)
    ndata = (points - NORMALIZE_MIN) / (NORMALIZE_MAX - NORMALIZE_MIN)
    return ndata * 2.0 - 1.0


def normalized_to_world(points: np.ndarray) -> np.ndarray:
    ndata = np.asarray(points, dtype=np.float32)
    ndata = (ndata + 1.0) / 2.0
    return ndata * (NORMALIZE_MAX - NORMALIZE_MIN) + NORMALIZE_MIN
