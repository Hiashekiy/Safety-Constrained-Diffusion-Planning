"""Adapter around the packaged iris_region library: the free-centre algorithm.

iris_region predicts one inscribed ellipse per square patch and turns it into a convex
safe region by adding one separating halfspace per obstacle boundary pixel. The library
lives in third_party/iris_region and is reached through iris_region.load_predictor; this
module keeps the class names the pipeline imports and does the metric bookkeeping:
crop the patch around a station, resample it to the patch size the network was trained
on, and map the returned patch-cell geometry back to metres.

NeuralIRISAdapter runs the free-centre model. RayIRISAdapter in ray_iris_adapter changes
only the algorithm, to the ray-initialised one.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ..geometry.batch import (areas_batch, contains_batch, pad_halfspaces, patches_batch,
                              vertices_from_halfspaces_batch)
from ..geometry.halfspaces import AREA_EPS


def _find_dir(*names: str) -> Path:
    for parent in Path(__file__).resolve().parents:
        for name in names:
            candidate = parent / name
            if candidate.is_dir():
                return candidate
    raise RuntimeError(f"{names} not found above {Path(__file__).resolve()}")


_IRIS_REGION_ROOT = _find_dir("third_party/iris_region")
if str(_IRIS_REGION_ROOT) not in sys.path:
    sys.path.insert(0, str(_IRIS_REGION_ROOT))


class NeuralIRISError(RuntimeError):
    """Raised when the crop, the model or the region construction cannot be used."""


@dataclass
class NeuralIRISRegion:
    """One station ellipse and convex safe region, all in metres."""
    centre: np.ndarray              # (2,) ellipse centre, world metres
    a: float                        # major semi-axis, metres
    b: float                        # minor semi-axis, metres
    theta: float                    # major-axis angle, radians
    A: np.ndarray                   # (m, 2) halfspaces: A @ x <= bias
    bias: np.ndarray                # (m,)
    vertices: Optional[np.ndarray]  # (k, 2) polygon vertices, world metres
    station_covered: bool           # whether the seed station lies inside

    def contains(self, points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        return np.all(pts @ self.A.T <= self.bias + tol, axis=1)

    def area(self) -> float:
        if self.vertices is None or len(self.vertices) < 3:
            return 0.0
        x, y = self.vertices[:, 0], self.vertices[:, 1]
        return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


class NeuralIRISAdapter:
    """Crop a metric patch, run iris_region, return metre-scale safe regions."""

    ALGORITHM = "free_center"

    def __init__(
        self,
        crop_m: float = 2.0,
        patch_size: int = 128,
        model_path: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        if crop_m <= 0 or patch_size <= 0:
            raise NeuralIRISError("crop_m and patch_size must be positive")
        self.crop_m = float(crop_m)
        self.patch_size = int(patch_size)
        self.device = device
        try:
            import iris_region
        except Exception as exc:  # pragma: no cover - import guard
            raise NeuralIRISError(
                f"iris_region is not importable from {_IRIS_REGION_ROOT}: {exc!r}") from exc
        try:
            self._predictor = iris_region.load_predictor(
                self.ALGORITHM, checkpoint=model_path, device=device)
        except Exception as exc:  # pragma: no cover - weight guard
            raise NeuralIRISError(
                f"iris_region cannot load {self.ALGORITHM}: {exc!r}") from exc
        if self._predictor.patch_size != self.patch_size:
            raise NeuralIRISError(
                f"iris_region {self.ALGORITHM} runs patch_size {self._predictor.patch_size}, "
                f"not {self.patch_size}")
        self.model_path = model_path

    @property
    def cell_m(self) -> float:
        return self.crop_m / self.patch_size

    def patch(self, blocked: np.ndarray, resolution_m: float, centre_m: Sequence[float]) -> np.ndarray:
        """Sample a square crop around centre_m onto a patch_size grid (row index = y)."""
        blocked = np.asarray(blocked)
        rows, cols = blocked.shape
        half = 0.5 * self.crop_m
        step = self.cell_m
        origin_x = float(centre_m[0]) - half
        origin_y = float(centre_m[1]) - half
        coords = (np.arange(self.patch_size) + 0.5) * step
        ci = np.floor((origin_x + coords) / resolution_m).astype(np.int64)
        ri = np.floor((origin_y + coords) / resolution_m).astype(np.int64)
        out = np.ones((self.patch_size, self.patch_size), dtype=np.uint8)  # outside the map is blocked
        valid_c = (ci >= 0) & (ci < cols)
        valid_r = (ri >= 0) & (ri < rows)
        if valid_c.any() and valid_r.any():
            out[np.ix_(valid_r, valid_c)] = (blocked[np.ix_(ri[valid_r], ci[valid_c])] > 0).astype(np.uint8)
        return out

    def infer(
        self,
        blocked: np.ndarray,
        centres_m: np.ndarray,
        resolution_m: float,
        batch_size: int = 64,
        on_invalid: str = "raise",
    ) -> List[NeuralIRISRegion]:
        """One safe region per station, in metres.

        iris_region returns Regions in patch cells: the halfspaces are divided by the cell
        size, their bias is shifted by A @ origin, and the centre becomes origin + cell * c,
        with origin the lower-left corner of the crop. Vertices come from the pairwise line
        intersections of the halfspaces. A station whose halfspaces are unusable raises
        NeuralIRISError naming the station index; there is no fallback region because the
        crop rectangle has never been separated from the obstacles and is not a safe set.
        """
        if on_invalid != "raise":
            raise ValueError(f"unknown on_invalid policy: {on_invalid!r}; only 'raise' is supported")
        centres_m = np.atleast_2d(np.asarray(centres_m, dtype=np.float64))
        if centres_m.size == 0:
            return []
        patches = patches_batch(blocked, resolution_m, centres_m, self.crop_m, self.patch_size)
        regions = self._predictor.predict_regions(patches, batch_size=batch_size)
        if len(regions) != len(centres_m):
            raise NeuralIRISError(
                f"iris_region returned {len(regions)} regions for {len(centres_m)} stations")

        for index, region in enumerate(regions):
            A_cells, bias_cells = region.halfspaces
            if A_cells is None or bias_cells is None or np.size(A_cells) == 0:
                raise NeuralIRISError(
                    f"station {index}: iris_region returned no halfspaces for the crop at "
                    f"{centres_m[index].tolist()} m"
                )

        scale = self.cell_m
        origin = centres_m - 0.5 * self.crop_m
        A_pad, bias_pad, counts = pad_halfspaces(
            [(region.halfspaces[0], region.halfspaces[1]) for region in regions])
        A = A_pad / scale
        bias = bias_pad + (A @ origin[:, :, None])[..., 0]
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(bias))):
            raise NeuralIRISError("iris_region halfspaces are not finite")
        c_cells = np.stack([np.asarray(region.center_cells, dtype=np.float64).reshape(2)
                            for region in regions])
        c_world = origin + scale * c_cells
        a_axis = np.array([region.semi_axis_major_cells for region in regions],
                          dtype=np.float64) * scale
        b_axis = np.array([region.semi_axis_minor_cells for region in regions],
                          dtype=np.float64) * scale
        theta = np.array([region.angle_rad for region in regions], dtype=np.float64)
        vertices, vertex_counts = vertices_from_halfspaces_batch(A, bias, counts)
        short = np.flatnonzero(vertex_counts < 3)
        if short.size:
            raise NeuralIRISError(
                f"station {int(short[0])}: iris_region region is not a bounded polygon")
        areas = areas_batch(vertices, vertex_counts)
        flat = np.flatnonzero(areas <= AREA_EPS)
        if flat.size:
            index = int(flat[0])
            raise NeuralIRISError(
                f"station {index}: iris_region region has non-positive area {areas[index]:.3e} m^2")
        covered = contains_batch(A, bias, counts, centres_m)

        return [NeuralIRISRegion(centre=c_world[i], a=float(a_axis[i]), b=float(b_axis[i]),
                                 theta=float(theta[i]),
                                 A=A[i, :counts[i]], bias=bias[i, :counts[i]],
                                 vertices=vertices[i, :vertex_counts[i]],
                                 station_covered=bool(covered[i]))
                for i in range(len(centres_m))]
