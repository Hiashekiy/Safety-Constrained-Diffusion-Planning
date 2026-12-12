"""Adapter around the packaged iris_region library: the ray-centre algorithm.

Same contract as NeuralIRISAdapter: crop a metric patch around a station, resample it to
the patch size the network was trained on, and map the patch-cell ellipse and halfspaces
back to metres. Only the model changes: the ray-centre net scores 32 rays through the
patch centre and decodes the ellipse centre as cand[argmax(pi)].

make_iris_adapter is the single entry point the pipeline scripts use. The default backend
is ray_iris, the ray-initialised model. Set GAUGE_IRIS_BACKEND=neural_iris, or pass
backend="neural_iris", to run the free-centre model instead.
"""

from __future__ import annotations

import os
from typing import Optional

from .neural_iris_adapter import NeuralIRISAdapter

BACKEND_ENV = "GAUGE_IRIS_BACKEND"
BACKENDS = ("neural_iris", "ray_iris")
DEFAULT_BACKEND = "ray_iris"
"""The ray-initialised model is the default; set GAUGE_IRIS_BACKEND=neural_iris to go back."""


class RayIRISAdapter(NeuralIRISAdapter):
    """Crop a metric patch, run the iris_region ray-centre model, return metre-scale regions."""

    ALGORITHM = "ray_center"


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
    free-centre model. Keyword arguments are forwarded unchanged (crop_m, patch_size,
    model_path, device).
    """
    if iris_backend_name(backend) == "ray_iris":
        return RayIRISAdapter(**kwargs)
    return NeuralIRISAdapter(**kwargs)
