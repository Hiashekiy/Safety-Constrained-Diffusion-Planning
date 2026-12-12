"""Adapter around the packaged iris_region library (third_party/iris_region).

Same contract as NeuralIRISAdapter: crop a metric patch around a station, resample it to
the patch size the network was trained on, and map the pixel-space ellipse and
half-spaces back to metres. Only the backend changes: the ray-centre algorithm scores 32
rays through the patch centre and decodes the ellipse centre as cand[argmax(pi)].

make_iris_adapter is the single entry point the pipeline scripts use. The default backend
is ray_iris, the ray-initialised model. Set GAUGE_IRIS_BACKEND=neural_iris, or pass
backend="neural_iris", to run the older Neural-IRIS model instead.
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

from ..geometry.batch import (areas_batch, contains_batch, pad_halfspaces, patches_batch,
                              vertices_from_halfspaces_batch)
from ..geometry.halfspaces import AREA_EPS
from .neural_iris_adapter import NeuralIRISAdapter, NeuralIRISError, NeuralIRISRegion, _find_dir

_IRIS_REGION_ROOT = _find_dir("third_party/iris_region")
if str(_IRIS_REGION_ROOT) not in sys.path:
    sys.path.insert(0, str(_IRIS_REGION_ROOT))

ALGORITHM = "ray_center"
"""The iris_region algorithm this adapter runs."""

BACKEND_ENV = "GAUGE_IRIS_BACKEND"
BACKENDS = ("neural_iris", "ray_iris")
DEFAULT_BACKEND = "ray_iris"
"""The ray-initialised model is the default; set GAUGE_IRIS_BACKEND=neural_iris to go back."""


class RayIRISAdapter(NeuralIRISAdapter):
    """Crop a metric patch, run iris_region, return metre-scale safe regions.

    The crop, the metric conversion and the polygon construction are inherited from
    NeuralIRISAdapter; __init__ loads the region predictor and infer re-words the failures.
    """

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
                ALGORITHM, checkpoint=model_path, device=device)
        except Exception as exc:  # pragma: no cover - weight guard
            raise NeuralIRISError(f"iris_region cannot load {ALGORITHM}: {exc!r}") from exc
        if self._predictor.patch_size != self.patch_size:
            raise NeuralIRISError(
                f"iris_region {ALGORITHM} runs patch_size {self._predictor.patch_size}, "
                f"not {self.patch_size}")
        self.model_path = model_path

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
        crop rectangle is not a safe set.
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
        a_axis = np.array([region.semi_axis_major_cells for region in regions], dtype=np.float64) * scale
        b_axis = np.array([region.semi_axis_minor_cells for region in regions], dtype=np.float64) * scale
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

def iris_backend_name(backend: Optional[str] = None) -> str:
    """Resolve the backend name: argument, then GAUGE_IRIS_BACKEND, then ray_iris."""
    raw = backend if backend is not None else os.environ.get(BACKEND_ENV, "")
    name = str(raw).strip().lower() or DEFAULT_BACKEND
    if name not in BACKENDS:
        raise ValueError(
            f"unknown IRIS backend {name!r}; expected one of {', '.join(BACKENDS)} "
            f"(set it with {BACKEND_ENV})"
        )
    return name


def make_iris_adapter(backend: Optional[str] = None, **kwargs) -> NeuralIRISAdapter:
    """Build the configured region adapter.

    backend=None reads GAUGE_IRIS_BACKEND and falls back to ray_iris, so an unset
    environment runs the ray-initialised model; GAUGE_IRIS_BACKEND=neural_iris selects the
    older Neural-IRIS model. Keyword arguments are forwarded unchanged (crop_m,
    patch_size, model_path, device).
    """
    if iris_backend_name(backend) == "ray_iris":
        return RayIRISAdapter(**kwargs)
    return NeuralIRISAdapter(**kwargs)
