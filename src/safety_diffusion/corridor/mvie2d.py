"""Maximum-volume inscribed ellipse in a 2D convex polygon.

The formulation is the one the vendored GCOPTER implementation uses, adapted to
two dimensions and written in the original (metre) frame:

  maximise    log det L
  subject to  a_i . p + ||L^T a_i|| <= b_i   for every halfspace,

with ``L`` lower triangular. The ellipse is ``{p + L u : ||u|| <= 1}``. Following
GCOPTER, the constraint violation is penalised with a smoothed hinge whose
smoothing width is ``mu`, the objective subtracts ``log L_ii``, and the gradient is
analytic. The solved ellipse is then shrunk by bisection until every halfspace
holds exactly, so callers always receive an inscribed ellipse rather than a
nearly inscribed one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .config import CorridorConfig
from .geometry2d import chebyshev_ball, as_halfspaces
from .lbfgs import LbfgsResult, minimise


@dataclass(frozen=True)
class Ellipse2D:
    """Axis-aligned-by-rotation ellipse ``{centre + rotation @ (radii * u)}``."""

    centre: np.ndarray
    rotation: np.ndarray
    radii: np.ndarray

    @property
    def matrix(self) -> np.ndarray:
        """The map ``u -> centre + matrix @ u`` that carries the unit disc."""
        return np.asarray(self.rotation, dtype=np.float64) @ np.diag(self.radii)

    @property
    def area(self) -> float:
        return float(np.pi * np.prod(self.radii))

    def contains(self, points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        matrix = self.matrix
        try:
            local = np.linalg.solve(matrix, (pts - self.centre).T).T
        except np.linalg.LinAlgError:
            return np.zeros(len(pts), dtype=bool)
        return np.linalg.norm(local, axis=1) <= 1.0 + tol

    def vertices(self, samples: int = 64) -> np.ndarray:
        angle = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
        unit = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        return self.centre + unit @ self.matrix.T


def _decode(q: np.ndarray, lam_eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Centre and triangular shape matrix from the five free variables."""
    centre = np.array([q[0], q[1]], dtype=np.float64)
    matrix = np.array([[q[2] * q[2] + lam_eps, 0.0],
                       [q[3], q[4] * q[4] + lam_eps]], dtype=np.float64)
    return centre, matrix


def _smoothed_hinge(mu: float, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """GCOPTER's smoothed hinge: zero cost for x <= 0, quadratic then linear."""
    out = np.zeros_like(x)
    derivative = np.zeros_like(x)
    linear = x > mu
    out[linear] = x[linear] - 0.5 * mu
    derivative[linear] = 1.0
    middle = (~linear) & (x > 0.0)
    if np.any(middle):
        scaled = x[middle] / mu
        square = scaled * scaled
        remainder = mu - 0.5 * x[middle]
        out[middle] = remainder * square * scaled
        derivative[middle] = square * (-0.5 * scaled + 3.0 * remainder / mu)
    return out, derivative


def mvie_cost(q: np.ndarray, A: np.ndarray, bias: np.ndarray, penalty: float,
              mu: float, lam_eps: float) -> Tuple[float, np.ndarray]:
    """Objective and analytic gradient of the penalised MVIE problem."""
    centre, matrix = _decode(q, lam_eps)
    scaled = A @ matrix
    norms = np.linalg.norm(scaled, axis=1)
    violation = norms + A @ centre - bias
    hinge, hinge_derivative = _smoothed_hinge(mu, violation)
    value = penalty * float(hinge.sum()) - float(np.log(matrix[0, 0]) + np.log(matrix[1, 1]))
    weight = penalty * hinge_derivative / norms
    gradient_matrix = (weight[:, None] * scaled).T @ A
    gradient_centre = (penalty * hinge_derivative) @ A
    gradient = np.empty(5)
    gradient[0:2] = gradient_centre
    gradient[2] = 2.0 * q[2] * gradient_matrix[0, 0] - 2.0 * q[2] / matrix[0, 0]
    gradient[3] = gradient_matrix[1, 0]
    gradient[4] = 2.0 * q[4] * gradient_matrix[1, 1] - 2.0 * q[4] / matrix[1, 1]
    return value, gradient


def _inscribe(centre: np.ndarray, matrix: np.ndarray, A: np.ndarray,
              bias: np.ndarray, steps: int = 60) -> np.ndarray:
    """Scale the matrix down about the centre until every halfspace holds."""
    def feasible(scale: float) -> bool:
        scaled = A @ (scale * matrix)
        return bool(np.all(np.linalg.norm(scaled, axis=1) + A @ centre <= bias + 1e-12))

    if feasible(1.0):
        return matrix
    low, high = 0.0, 1.0
    for _ in range(steps):
        middle = 0.5 * (low + high)
        if feasible(middle):
            low = middle
        else:
            high = middle
    return matrix * max(low, 1e-12)


def _ellipse_from_matrix(centre: np.ndarray, matrix: np.ndarray) -> Ellipse2D:
    """Rotation and semi-axes of ``{centre + matrix u}`` with a right-handed rotation."""
    u, singular, _ = np.linalg.svd(matrix)
    if np.linalg.det(u) < 0.0:
        u = u.copy()
        u[:, 1] = -u[:, 1]
    return Ellipse2D(centre=np.asarray(centre, dtype=np.float64),
                     rotation=u, radii=np.asarray(singular, dtype=np.float64))


def max_volume_inscribed_ellipse(A: np.ndarray, bias: np.ndarray,
                                 config: CorridorConfig,
                                 max_iterations: Optional[int] = None
                                 ) -> Optional[Ellipse2D]:
    """Largest inscribed ellipse, or None when the region has no interior."""
    A, bias = as_halfspaces(A, bias)
    if len(A) < 3:
        return None
    ball = chebyshev_ball(A, bias)
    if ball is None:
        return None
    centre0, radius0 = ball
    scale = float(radius0)
    if scale <= 0.0:
        return None
    scaled_bias = (bias - A @ centre0) / scale
    penalty = float(config.mvie_penalty)
    mu = float(config.mvie_smooth_mu)
    lam_eps = float(config.mvie_lambda_eps)
    objective = lambda q: mvie_cost(q, A, scaled_bias, penalty, mu, lam_eps)
    start = np.array([0.0, 0.0, 1.0, 0.0, 1.0])
    result: LbfgsResult = minimise(objective, start, memory=config.lbfgs_memory,
                                   max_iterations=max_iterations or config.lbfgs_max_iterations,
                                   gtol=config.lbfgs_gtol)
    centre_local, matrix_local = _decode(result.x, lam_eps)
    if not np.all(np.isfinite(matrix_local)) or np.linalg.det(matrix_local) <= 0.0:
        return None
    centre = centre0 + scale * centre_local
    matrix = _inscribe(centre, scale * matrix_local, A, bias)
    if np.linalg.det(matrix) <= 0.0:
        return None
    return _ellipse_from_matrix(centre, matrix)
