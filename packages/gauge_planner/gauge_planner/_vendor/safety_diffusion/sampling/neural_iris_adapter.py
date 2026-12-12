"""Adapter around the vendored Neural-IRIS module (Neural-IRIS/).

Neural-IRIS predicts one inscribed ellipse per square patch and turns it into a
convex safe region by adding one separating halfspace per obstacle boundary
pixel.  Both steps stay inside the module; this adapter only (a) crops a metric
patch around a station, (b) resamples it to the patch size the network was
trained on and (c) maps the returned pixel-space geometry back to metres.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ..geometry.halfspaces import AREA_EPS, ordered_ring

def _find_dir(*names: str) -> Path:
    for parent in Path(__file__).resolve().parents:
        for name in names:
            candidate = parent / name
            if candidate.is_dir():
                return candidate
    raise RuntimeError(f"{names} not found above {Path(__file__).resolve()}")


_NEURAL_IRIS = _find_dir("third_party/Neural-IRIS", "Neural-IRIS")
if str(_NEURAL_IRIS) not in sys.path:
    sys.path.insert(0, str(_NEURAL_IRIS))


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
    """Crop a metric patch, run Neural-IRIS, return metre-scale safe regions."""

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
            from src.neural_iris import infer_safe_region_batch_halfspaces
        except Exception as exc:  # pragma: no cover - import guard
            raise NeuralIRISError(f"Neural-IRIS is not importable: {exc!r}") from exc
        self._batch = infer_safe_region_batch_halfspaces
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

        A region is only returned when Neural-IRIS produced usable halfspaces
        (finite, bounded polygon with positive area) *and* the seed station lies
        inside it. Otherwise `NeuralIRISError` is raised naming the station
        index: there is no fallback region, because the crop rectangle has never
        been separated from the obstacles and is not a safe set.
        """
        if on_invalid != "raise":
            raise ValueError(f"unknown on_invalid policy: {on_invalid!r}; only 'raise' is supported")
        centres_m = np.atleast_2d(np.asarray(centres_m, dtype=np.float64))
        if centres_m.size == 0:
            return []
        patches = np.stack([self.patch(blocked, resolution_m, c) for c in centres_m])
        a_mat, b_vec, p_mat, c_pix = self._batch(
            patches, patch_size=self.patch_size, device=self.device, model_path=self.model_path
        )

        scale = self.cell_m
        half = 0.5 * self.crop_m
        regions: List[NeuralIRISRegion] = []
        for index, (centre, A_px, bias_px, P_px, c_px) in enumerate(
                zip(centres_m, a_mat, b_vec, p_mat, c_pix)):
            origin = np.array([centre[0] - half, centre[1] - half], dtype=np.float64)
            if A_px is None or bias_px is None:
                raise NeuralIRISError(
                    f"station {index}: Neural-IRIS returned no halfspaces for the crop at "
                    f"{centre.tolist()} m"
                )
            A = np.asarray(A_px, dtype=np.float64) / scale
            bias = np.asarray(bias_px, dtype=np.float64) + A @ origin
            if not (np.all(np.isfinite(A)) and np.all(np.isfinite(bias))):
                raise NeuralIRISError(
                    f"station {index}: Neural-IRIS halfspaces are not finite"
                )
            c_world = origin + scale * np.asarray(c_px, dtype=np.float64)
            a_axis, b_axis, theta = self._axes_from_matrix(np.asarray(P_px, dtype=np.float64), scale)
            vertices = self._vertices(A, bias, c_world)
            if vertices is None or len(vertices) < 3:
                raise NeuralIRISError(
                    f"station {index}: Neural-IRIS region is not a bounded polygon"
                )
            reg = NeuralIRISRegion(
                centre=c_world, a=a_axis, b=b_axis, theta=theta,
                A=A, bias=bias, vertices=vertices, station_covered=False,
            )
            if reg.area() <= AREA_EPS:
                raise NeuralIRISError(
                    f"station {index}: Neural-IRIS region has non-positive area "
                    f"{reg.area():.3e} m^2"
                )
            reg.station_covered = bool(reg.contains(centre[None, :])[0])
            if not reg.station_covered:
                raise NeuralIRISError(
                    f"station {index}: seed station {centre.tolist()} m is outside the "
                    "generated safe region"
                )
            regions.append(reg)
        return regions

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _vertices(A: np.ndarray, bias: np.ndarray, interior: np.ndarray) -> Optional[np.ndarray]:
        """Vertices of {x : Ax <= bias} from the pairwise line intersections.

        Every vertex of a convex polygon is the intersection of two edge lines,
        so the pairs are solved in one numpy call and filtered by feasibility.
        A Neural-IRIS region has 6 to 8 halfspaces, which makes this exact and
        about twenty times cheaper than a qhull round trip per region; the 80
        regions of one sample are built on every request.
        """
        del interior  # kept for signature compatibility with the qhull version
        A = np.asarray(A, dtype=np.float64)
        bias = np.asarray(bias, dtype=np.float64).reshape(-1)
        m = len(A)
        if m < 3:
            return None
        left, right = np.triu_indices(m, 1)
        a1, a2 = A[left], A[right]
        determinant = a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]
        usable = np.abs(determinant) > 1e-12
        if not usable.any():
            return None
        a1, a2 = a1[usable], a2[usable]
        b1, b2 = bias[left][usable], bias[right][usable]
        det = determinant[usable]
        x = (b1 * a2[:, 1] - b2 * a1[:, 1]) / det
        y = (a1[:, 0] * b2 - a2[:, 0] * b1) / det
        candidates = np.stack([x, y], axis=1)
        tolerance = 1e-9 * max(1.0, float(np.max(np.abs(bias))))
        feasible = np.all(candidates @ A.T <= bias + tolerance, axis=1)
        points = candidates[feasible]
        if len(points) < 3:
            return None
        return ordered_ring(points)

    @staticmethod
    def _axes_from_matrix(P_px: np.ndarray, scale: float):
        """Neural-IRIS returns P with eigenvalues 1/axis in patch pixels (get_ellipse_points inverts P)."""
        try:
            evals, evecs = np.linalg.eigh(P_px)
        except np.linalg.LinAlgError:
            return 0.0, 0.0, 0.0
        order = np.argsort(evals)[::-1]    # descending eigenvalue = major axis
        evals = np.clip(evals[order], 1e-12, None)
        major = evecs[:, order[0]]
        a_axis = float(scale / evals[0])
        b_axis = float(scale / evals[1])
        theta = float(np.arctan2(major[1], major[0]))
        return a_axis, b_axis, theta