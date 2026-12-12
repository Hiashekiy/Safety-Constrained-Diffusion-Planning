"""The unified predictor: one entry point for both algorithms (contract section 4).

    from iris_region import load_predictor
    predictor = load_predictor(algorithm="ray_center", checkpoint=None, device="cpu")
    regions = predictor.predict_regions(patches, batch_size=64)
    regions = predictor.predict_trajectory(occupancy, positions, 0.25, 2.0, batch_size=80)

predict_regions works on bare 128x128 patches, which carry no metric scale, so one patch
cell is reported as one metre there. predict_trajectory maps a crop of 2*crop_metres onto
the patch and reports true metres.

Both algorithms share the same decode tail: the network vector [dx, dy, a, b, sin, cos]
becomes the quadratic form P and the ellipse centre, the obstacle boundary points become
the cut half-spaces, and the sorted axes re-orient the angle onto the longer axis.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

from .accelerate import (cast_ranges_stack, effective_half_precision, iter_chunks,
                         resolve_batch_size, resolve_ray_workers,
                         sample_trajectory_patches, autocast_context)
from .common.ellipse import ellipse_from_vector
from .common.halfspaces import generate_safe_region
from .common.metrics import ellipse_collision_flags, make_grid
from .common.raster import obstacle_boundary_points
from .assets import resolve_weights
from .ray_center.features import ray_feature_map
from .ray_center.model import RayCenterNet
from .free_center.model import FreeCenterNet
from .region import Region, RegionError, build_regions, make_region

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_CONFIG_PATH = {
    "free_center": os.path.join(_ROOT, "iris_region", "free_center", "config.json"),
    "ray_center": os.path.join(_ROOT, "iris_region", "ray_center", "config.json"),
}
ALGORITHMS = ("free_center", "ray_center")


def load_config(algorithm):
    """The algorithm's own config.json as a dict; raises RegionError when unreadable."""
    path = _CONFIG_PATH.get(algorithm)
    if path is None:
        raise RegionError("unknown algorithm %r, expected one of %s"
                          % (algorithm, ", ".join(ALGORITHMS)))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except OSError as exc:
        raise RegionError("cannot read %s config at %s: %s" % (algorithm, path, exc)) from exc


def resolve_checkpoint(checkpoint, algorithm):
    """Absolute checkpoint path; see iris_region.assets for the resolution order."""
    path, _source = resolve_weights(algorithm, checkpoint=checkpoint,
                                    config_checkpoint=load_config(algorithm).get("checkpoint"))
    return path


@dataclass
class EllipseFit:
    """One decoded ellipse in patch cells, before the metres conversion."""

    center_cells: np.ndarray
    semi_axis_a_cells: float
    semi_axis_b_cells: float
    angle_rad: float
    a_mat_cells: np.ndarray
    b_vec_cells: np.ndarray
    vector: Optional[np.ndarray] = None
    index: int = -1
    feasible: Optional[bool] = None


def _regions_from_fits(algorithm, fits, patch_size, metres_per_cell, origins_metres=None,
                       stations_metres=None):
    """Padded fit stacks -> Regions, one vectorised vertex pass for the whole batch."""
    if not fits:
        return []
    face_counts = np.array([np.asarray(fit.b_vec_cells, dtype=float).reshape(-1).shape[0]
                            for fit in fits], dtype=np.int64)
    width = int(face_counts.max()) if face_counts.size else 0
    a_stack = np.zeros((len(fits), width, 2), dtype=float)
    b_stack = np.zeros((len(fits), width), dtype=float)
    for index, fit in enumerate(fits):
        a_mat = np.asarray(fit.a_mat_cells, dtype=float).reshape(-1, 2)
        b_vec = np.asarray(fit.b_vec_cells, dtype=float).reshape(-1)
        if a_mat.shape[0] != b_vec.shape[0]:
            raise RegionError("half-space normal and offset counts differ: %d vs %d"
                              % (a_mat.shape[0], b_vec.shape[0]))
        a_stack[index, :a_mat.shape[0]] = a_mat
        b_stack[index, :b_vec.shape[0]] = b_vec
    return build_regions(
        algorithm,
        centers_cells=np.stack([np.asarray(fit.center_cells, dtype=float).reshape(2)
                                for fit in fits], axis=0),
        semi_axis_a_cells=np.array([fit.semi_axis_a_cells for fit in fits], dtype=float),
        semi_axis_b_cells=np.array([fit.semi_axis_b_cells for fit in fits], dtype=float),
        angles_rad=np.array([fit.angle_rad for fit in fits], dtype=float),
        a_stack=a_stack, b_stack=b_stack, face_counts=face_counts,
        patch_size=patch_size, metres_per_cell=metres_per_cell,
        origins_metres=origins_metres, stations_metres=stations_metres)


class Predictor:
    """Loads one algorithm and turns occupancy patches into Regions."""

    def __init__(self, algorithm, checkpoint=None, device="cpu", config=None,
                 batch_size=None, ray_workers=None, half_precision=None,
                 precision="float32"):
        if algorithm not in ALGORITHMS:
            raise RegionError("unknown algorithm %r, expected one of %s"
                              % (algorithm, ", ".join(ALGORITHMS)))
        self.algorithm = algorithm
        self.config = load_config(algorithm) if config is None else dict(config)
        self.patch_size = int(self.config.get("patch_size", 128))
        self.checkpoint, self.checkpoint_source = resolve_weights(
            algorithm, checkpoint=checkpoint,
            config_checkpoint=self.config.get("checkpoint"))
        self.device = torch.device(device or "cpu")

        accelerate = self.config.get("accelerate", {}) or {}
        self.batch_size = resolve_batch_size(
            batch_size if batch_size is not None else accelerate.get("batch_size"), 1 << 30)
        self.ray_workers = resolve_ray_workers(
            ray_workers if ray_workers is not None else accelerate.get("ray_workers"))
        requested_half = (accelerate.get("half_precision", False)
                          if half_precision is None else half_precision)
        self.half_precision = effective_half_precision(self.device, requested_half)

        self.decode = str(self.config.get("decode", "argmax")).strip().lower()
        if self.decode not in ("argmax", "safety_filter"):
            raise RegionError("decode must be 'argmax' or 'safety_filter', got %r"
                              % (self.config.get("decode"),))
        if precision not in ("float32", "float64"):
            raise RegionError("precision must be 'float32' or 'float64', got %r" % (precision,))
        self.precision = precision
        self.torch_dtype = torch.float64 if precision == "float64" else torch.float32
        # The decode arithmetic follows the frozen reference per algorithm; a float64
        # network output has no float32 rounding to reproduce, so it decodes in float64.
        self.decode_precision = "float64" if precision == "float64" else (
            "float32" if algorithm == "free_center" else "float64")
        self.ray_margin_cells = float(self.config.get("ray_margin_cells", 1.0))
        self.origin_cells = tuple(float(v) for v in
                                  self.config.get("origin", [self.patch_size / 2.0] * 2))
        self._model = None

    # ------------------------------------------------------------------ model loading
    def _load_model(self):
        if self._model is not None:
            return self._model
        if self.algorithm == "free_center":
            model = FreeCenterNet()
        else:
            model = RayCenterNet(num_rays=int(self.config.get("num_rays", 32)),
                                  patch_size=self.patch_size)
            model.ray_margin_cells = self.ray_margin_cells
        try:
            state_dict = torch.load(self.checkpoint, map_location=self.device, weights_only=True)
        except TypeError:  # torch < 2.0 has no weights_only
            state_dict = torch.load(self.checkpoint, map_location=self.device)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            raise RegionError("%s checkpoint does not fit the %s network: %s"
                              % (self.algorithm, self.algorithm, exc)) from exc
        model.to(self.device).to(self.torch_dtype).eval()
        self._model = model
        return model

    # ------------------------------------------------------------------- public API
    def predict_regions(self, patches, batch_size=None) -> List[Region]:
        """One Region per patch. patches is (N, patch_size, patch_size), 1 = obstacle."""
        occupancy = self._as_patch_stack(patches)
        total = occupancy.shape[0]
        if total == 0:
            return []
        fits = self._predict_fits(occupancy, batch_size)
        return _regions_from_fits(self.algorithm, fits, self.patch_size, 1.0)

    def predict_vectors(self, patches, batch_size=None) -> np.ndarray:
        """Raw (N, 6) network vectors [dx, dy, a, b, sin, cos], the training-side layout.

        predict_regions sorts the two semi-axes for the Region contract; the evaluator
        needs the unsorted label convention, so it reads the vectors from here.
        """
        occupancy = self._as_patch_stack(patches)
        if occupancy.shape[0] == 0:
            return np.zeros((0, 6), dtype=float)
        fits = self._predict_fits(occupancy, batch_size)
        return np.stack([np.asarray(fit.vector, dtype=float) for fit in fits], axis=0)

    def predict_trajectory(self, occupancy, positions_metres, resolution_metres_per_cell=0.25,
                           crop_metres=2.0, batch_size=None) -> List[Region]:
        """One Region per station, in metres, from one whole-map occupancy grid."""
        grid = np.asarray(occupancy)
        if grid.ndim != 2:
            raise RegionError("occupancy must be 2-D, got shape %r" % (grid.shape,))
        positions = np.asarray(positions_metres, dtype=float)
        if positions.ndim == 1 and positions.size == 0:
            return []
        positions = positions.reshape(-1, 2)
        if positions.size == 0:
            return []

        try:
            patches, metres_per_cell = sample_trajectory_patches(
                grid, positions, resolution_metres_per_cell, crop_metres,
                patch_size=self.patch_size)
        except ValueError as exc:
            raise RegionError(str(exc)) from exc

        fits = self._predict_fits(patches, batch_size)
        half_extent = 0.5 * float(self.patch_size) * metres_per_cell
        return _regions_from_fits(self.algorithm, fits, self.patch_size, metres_per_cell,
                                  origins_metres=positions - half_extent,
                                  stations_metres=positions)

    def describe(self) -> dict:
        return {
            "algorithm": self.algorithm,
            "checkpoint": self.checkpoint,
            "checkpoint_source": self.checkpoint_source,
            "device": str(self.device),
            "patch_size": self.patch_size,
            "batch_size": self.batch_size,
            "ray_workers": self.ray_workers,
            "half_precision": self.half_precision,
            "decode": self.decode if self.algorithm == "ray_center" else "regression",
            "precision": self.precision,
        }

    # ------------------------------------------------------------------- internals
    def _as_patch_stack(self, patches):
        occupancy = np.asarray(patches)
        if occupancy.ndim != 3:
            raise RegionError("patches must be (N, H, W), got shape %r" % (occupancy.shape,))
        expected = (self.patch_size, self.patch_size)
        if occupancy.shape[1:] != expected:
            raise RegionError("patches must be %dx%d, got %r"
                              % (expected[0], expected[1], occupancy.shape[1:]))
        return occupancy

    def _predict_fits(self, occupancy, batch_size=None) -> List[EllipseFit]:
        total = occupancy.shape[0]
        batch = resolve_batch_size(self.batch_size if batch_size is None else batch_size, total)
        if self.algorithm == "free_center":
            return self._fits_free_center(occupancy, batch)
        return self._fits_ray_center(occupancy, batch)

    def _fits_free_center(self, occupancy, batch):
        model = self._load_model()
        fits = []
        with torch.no_grad():
            for lo, hi in iter_chunks(occupancy.shape[0], batch):
                masks = torch.from_numpy(occupancy[lo:hi].astype(np.float32))
                masks = masks.unsqueeze(1).to(self.device).to(self.torch_dtype)
                with autocast_context(self.device, self.half_precision):
                    vectors = model(masks)
                vectors = vectors.to(self.torch_dtype).cpu().numpy()
                for row, patch in zip(vectors, occupancy[lo:hi]):
                    fits.append(self._fit_from_vector(row, patch,
                                                      center_precision=self.decode_precision))
        return fits

    def _fits_ray_center(self, occupancy, batch):
        model = self._load_model()
        num_rays = int(model.num_rays)
        ranges = cast_ranges_stack(occupancy, origin=self.origin_cells, num_rays=num_rays,
                                   workers=self.ray_workers)
        grid_x, grid_y = make_grid(self.patch_size, device=self.device)
        grid_x, grid_y = grid_x.to(self.torch_dtype), grid_y.to(self.torch_dtype)
        fits = []
        with torch.no_grad():
            for lo, hi in iter_chunks(occupancy.shape[0], batch):
                count = hi - lo
                occ_t = torch.from_numpy(occupancy[lo:hi].astype(np.float32))
                occ_t = occ_t.unsqueeze(1).to(self.device).to(self.torch_dtype)
                rng = torch.from_numpy(ranges[lo:hi]).to(self.device).to(self.torch_dtype)
                dirs = model.ray_dirs.reshape(1, num_rays, 2).expand(count, -1, -1)
                with autocast_context(self.device, self.half_precision):
                    feats = ray_feature_map(dirs, rng, grid_x.expand(count, -1, -1),
                                            grid_y.expand(count, -1, -1))
                    out = model(occ_t, feats, rng)
                cand = out["cand"].to(self.torch_dtype).cpu().numpy()
                semi_a = out["a"].to(self.torch_dtype).cpu().numpy()
                semi_b = out["b"].to(self.torch_dtype).cpu().numpy()
                theta = out["theta"].to(self.torch_dtype).cpu().numpy()
                pi = out["pi"].to(self.torch_dtype).cpu().numpy()
                for offset in range(count):
                    patch = occupancy[lo + offset]
                    index, feasible = self._decode_index(cand[offset], semi_a[offset],
                                                         semi_b[offset], theta[offset],
                                                         pi[offset], patch)
                    fit = self._fit_from_vector(
                        self._vector_for_index(cand[offset], index, semi_a[offset],
                                               semi_b[offset], theta[offset]), patch,
                        center_precision=self.decode_precision)
                    fit.index = int(index)
                    fit.feasible = feasible
                    fits.append(fit)
        return fits

    def _decode_index(self, cand, semi_a, semi_b, theta, pi, patch):
        """(index, feasible) for one sample under the configured decode rule."""
        if self.decode != "safety_filter":
            return int(np.argmax(pi)), None
        num_rays = int(cand.shape[0])
        stacked = np.repeat((np.asarray(patch) > 0)[None, ...], num_rays, axis=0)
        flags, _worst = ellipse_collision_flags(
            cand, np.full(num_rays, float(semi_a)), np.full(num_rays, float(semi_b)),
            np.full(num_rays, float(theta)), stacked)
        free = ~flags
        if bool(free.any()):
            return int(np.where(free, pi, -np.inf).argmax()), True
        return int(np.argmax(pi)), False

    def _vector_for_index(self, cand, index, semi_a, semi_b, theta):
        """(6,) [dx, dy, a, b, sin, cos] for one selected candidate, float64."""
        center = np.asarray(cand[index], dtype=np.float64)
        half = float(self.patch_size) * 0.5
        return np.array([center[0] - half, center[1] - half, float(semi_a), float(semi_b),
                         math.sin(float(theta)), math.cos(float(theta))], dtype=np.float64)

    def _fit_from_vector(self, vector, patch, center_precision="float64") -> EllipseFit:
        p_mat, center = ellipse_from_vector(vector, patch_size=self.patch_size,
                                           center_precision=center_precision)
        points = obstacle_boundary_points(np.asarray(patch) > 0)
        a_mat, b_vec = generate_safe_region(p_mat, center, points, patch_size=self.patch_size)
        return EllipseFit(
            center_cells=center,
            semi_axis_a_cells=float(vector[2]),
            semi_axis_b_cells=float(vector[3]),
            angle_rad=math.atan2(float(vector[4]), float(vector[5])),
            a_mat_cells=np.asarray(a_mat, dtype=float),
            b_vec_cells=np.asarray(b_vec, dtype=float),
            vector=np.asarray(vector, dtype=float).reshape(6),
        )


def load_predictor(algorithm, checkpoint=None, device="cpu", **overrides) -> Predictor:
    """Load one algorithm; the checkpoint defaults to that algorithm's frozen weights."""
    return Predictor(algorithm=algorithm, checkpoint=checkpoint, device=device, **overrides)
