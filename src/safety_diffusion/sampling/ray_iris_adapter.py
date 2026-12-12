"""Adapter around the vendored ray_iris package (third_party/ray_iris).

Same contract as NeuralIRISAdapter: crop a metric patch around a station, resample it to
the patch size the network was trained on, and map the pixel-space ellipse and
half-spaces back to metres. Only the backend changes: ray_iris scores 32 rays through the
patch centre and decodes the ellipse centre as cand[argmax(pi)].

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
from ..geometry.halfspaces import AREA_EPS, axes_from_matrices
from .neural_iris_adapter import NeuralIRISAdapter, NeuralIRISError, NeuralIRISRegion, _find_dir

_RAY_IRIS = _find_dir("third_party/ray_iris")
if str(_RAY_IRIS.parent) not in sys.path:
    sys.path.insert(0, str(_RAY_IRIS.parent))

BACKEND_ENV = "GAUGE_IRIS_BACKEND"
BACKENDS = ("neural_iris", "ray_iris")
DEFAULT_BACKEND = "ray_iris"
"""The ray-initialised model is the default; set GAUGE_IRIS_BACKEND=neural_iris to go back."""


class RayIRISAdapter(NeuralIRISAdapter):
    """Crop a metric patch, run ray_iris, return metre-scale safe regions.

    The crop, the metric conversion and the polygon construction are inherited from
    NeuralIRISAdapter; __init__ swaps the batch backend and infer re-words the failures.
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
            import ray_iris
        except Exception as exc:  # pragma: no cover - import guard
            raise NeuralIRISError(f"ray_iris is not importable: {exc!r}") from exc
        self._batch = ray_iris.infer_ray_region_batch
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

        ray_iris returns (A, b, P, c) in patch pixels: A is divided by the cell size, b is
        shifted by A @ origin, and the centre becomes origin + cell * c, with origin the
        lower-left corner of the crop. Vertices come from the pairwise line intersections
        of the halfspaces. A station whose halfspaces are unusable raises
        NeuralIRISError naming the station index; there is no fallback region because the
        crop rectangle is not a safe set.
        """
        if on_invalid != "raise":
            raise ValueError(f"unknown on_invalid policy: {on_invalid!r}; only 'raise' is supported")
        centres_m = np.atleast_2d(np.asarray(centres_m, dtype=np.float64))
        if centres_m.size == 0:
            return []
        patches = patches_batch(blocked, resolution_m, centres_m, self.crop_m, self.patch_size)
        a_mat, b_vec, p_mat, c_pix = self._batch(
            patches, patch_size=self.patch_size, device=self.device, model_path=self.model_path
        )

        for index, (A_px, bias_px) in enumerate(zip(a_mat, b_vec)):
            if A_px is None or bias_px is None:
                raise NeuralIRISError(
                    f"station {index}: ray_iris returned no halfspaces for the crop at "
                    f"{centres_m[index].tolist()} m"
                )

        scale = self.cell_m
        origin = centres_m - 0.5 * self.crop_m
        A_pad, bias_pad, counts = pad_halfspaces(list(zip(a_mat, b_vec)))
        A = A_pad / scale
        bias = bias_pad + (A @ origin[:, :, None])[..., 0]
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(bias))):
            raise NeuralIRISError("ray_iris halfspaces are not finite")
        c_world = origin + scale * np.stack(c_pix).astype(np.float64)
        a_axis, b_axis, theta = axes_from_matrices(np.stack(p_mat).astype(np.float64), scale)
        vertices, vertex_counts = vertices_from_halfspaces_batch(A, bias, counts)
        short = np.flatnonzero(vertex_counts < 3)
        if short.size:
            raise NeuralIRISError(
                f"station {int(short[0])}: ray_iris region is not a bounded polygon")
        areas = areas_batch(vertices, vertex_counts)
        flat = np.flatnonzero(areas <= AREA_EPS)
        if flat.size:
            index = int(flat[0])
            raise NeuralIRISError(
                f"station {index}: ray_iris region has non-positive area {areas[index]:.3e} m^2")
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
