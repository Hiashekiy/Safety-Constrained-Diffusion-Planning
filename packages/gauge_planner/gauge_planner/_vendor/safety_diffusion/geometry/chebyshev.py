"""Two-stage Chebyshev centre of a convex polygon (the V1 Gauge centre design).

Stage 1 - the largest inscribed circle, i.e. the largest safety margin:

    max_{c, r}  r      s.t.  a_j . c + r <= b_j      for every edge j

with unit normals `a_j`, which gives the optimal radius `r*`.

Stage 2 - the tie break with the guide point `q`:

    c = argmin ||c - q||^2      s.t.  a_j . c <= b_j - r*

`C* = {c : a_j . c <= b_j - r*}` is exactly the set of centres that achieve the
maximum radius, so stage 2 never gives up margin: when the optimal centre is
unique `C*` is a single point and stage 2 changes nothing, and when it is not
(unique only for shapes such as a rectangle, where `C*` is a segment) stage 2
picks the point of `C*` closest to the guide point.

Both stages are solved by enumeration instead of by an iterative solver, so the
result is exact and deterministic. In `(c_x, c_y, r)` the stage-1 LP attains its
optimum at a vertex of the feasible polyhedron, where three constraints are
active; the projection of `q` onto the convex set `C*` is `q` itself when `q`
lies inside, otherwise the projection of `q` onto one constraint line or the
intersection of two of them.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from typing import Tuple

import numpy as np

from .halfspaces import GeometryError


@lru_cache(maxsize=64)
def _triples(count: int) -> np.ndarray:
    return np.array(list(combinations(range(count), 3)), dtype=np.int64)


@lru_cache(maxsize=64)
def _pairs(count: int) -> np.ndarray:
    return np.array(list(combinations(range(count), 2)), dtype=np.int64)


def _tolerance(bias: np.ndarray) -> float:
    """Feasibility slack relative to the size of the polygon."""
    return 1e-9 * max(1.0, float(np.max(np.abs(bias))))


def _check(A: np.ndarray, bias: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    A = np.asarray(A, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64).reshape(-1)
    if A.ndim != 2 or A.shape[1] != 2 or len(A) != len(bias):
        raise GeometryError(f"expected (m, 2) normals and (m,) offsets, got {A.shape} and {bias.shape}")
    if len(A) < 3:
        raise GeometryError(f"a bounded 2D polygon needs at least 3 halfspaces, got {len(A)}")
    return A, bias


def max_inscribed_circle(A: np.ndarray, bias: np.ndarray) -> Tuple[np.ndarray, float]:
    """Stage 1: a centre of the largest inscribed circle and its radius.

    Every vertex of the feasible polyhedron in `(c_x, c_y, r)` is the solution
    of three active constraints, so enumerating the triples of edges finds the
    optimum exactly. The optimum of the LP is attained at such a vertex because
    the optimal face is bounded (the polygon is bounded).
    """
    A, bias = _check(A, bias)
    tol = _tolerance(bias)
    triples = _triples(len(A))
    system = np.empty((len(triples), 3, 3), dtype=np.float64)
    system[:, :, :2] = A[triples]
    system[:, :, 2] = 1.0
    usable = np.abs(np.linalg.det(system)) > 1e-12
    if not usable.any():
        raise GeometryError("no three halfspaces are independent, the polygon is not bounded")
    solution = np.linalg.solve(system[usable], bias[triples][usable][..., None])[..., 0]
    centre = solution[:, :2]
    radius = solution[:, 2]
    feasible = np.all(centre @ A.T + radius[:, None] <= bias + tol, axis=1)
    if not feasible.any():
        raise GeometryError("the halfspaces have no common point, the polygon is empty")
    best = int(np.argmax(np.where(feasible, radius, -np.inf)))
    if radius[best] <= 0.0:
        # An empty polygon still has points in (c, r) space, with a negative
        # radius: no circle of positive radius fits, so there is no centre.
        raise GeometryError(
            f"the polygon has no interior, the largest inscribed circle has radius "
            f"{radius[best]:.3e} m"
        )
    return centre[best].copy(), float(radius[best])


def project_onto(A: np.ndarray, rhs: np.ndarray, q: np.ndarray,
                 fallback: np.ndarray) -> np.ndarray:
    """Closest point to `q` in the convex set `{c : A c <= rhs}`.

    `fallback` (a point known to be feasible) is returned when no enumerated
    candidate passes the feasibility test, which only happens through rounding.
    """
    A = np.asarray(A, dtype=np.float64)
    rhs = np.asarray(rhs, dtype=np.float64).reshape(-1)
    q = np.asarray(q, dtype=np.float64).reshape(2)
    tol = _tolerance(rhs)
    if np.all(A @ q <= rhs + tol):
        return q.copy()
    candidates = [q - np.maximum(A @ q - rhs, 0.0)[:, None] * A]
    pairs = _pairs(len(A))
    block = A[pairs]
    determinant = block[:, 0, 0] * block[:, 1, 1] - block[:, 0, 1] * block[:, 1, 0]
    usable = np.abs(determinant) > 1e-12
    if usable.any():
        candidates.append(np.linalg.solve(block[usable], rhs[pairs][usable][..., None])[..., 0])
    candidates = np.vstack(candidates)
    feasible = np.all(candidates @ A.T <= rhs + tol, axis=1)
    if not feasible.any():
        return np.asarray(fallback, dtype=np.float64).reshape(2).copy()
    distance = ((candidates - q) ** 2).sum(axis=1)
    best = int(np.argmin(np.where(feasible, distance, np.inf)))
    return candidates[best].copy()


def chebyshev_centre(A: np.ndarray, bias: np.ndarray,
                     q: np.ndarray) -> Tuple[np.ndarray, float, bool]:
    """Two-stage centre: `(centre, radius, stage2_moved)`.

    `stage2_moved` says whether the tie break moved the centre away from the
    stage-1 vertex, i.e. whether the largest inscribed circle had several
    optimal centres.
    """
    A, bias = _check(A, bias)
    stage1, radius = max_inscribed_circle(A, bias)
    if radius <= 10.0 * _tolerance(bias):
        raise GeometryError(
            f"the largest inscribed circle has radius {radius:.3e} m, "
            "the polygon has no usable interior"
        )
    centre = project_onto(A, bias - radius, q, fallback=stage1)
    return centre, radius, bool(np.linalg.norm(centre - stage1) > 1e-9)
