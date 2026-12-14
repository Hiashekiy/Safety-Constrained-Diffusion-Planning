"""Limited-memory BFGS for the MVIE subproblem.

The two-loop recursion and the history bookkeeping follow the vendored GCOPTER
``lbfgs.hpp`` (memory 18, past 3, gradient tolerance 1e-7). The line search is
an Armijo backtracking search instead of the original's bracketing search: the
MVIE cost is smooth away from the smoothing knee and the backtracking search is
enough to reach a stationary point, which the unit tests confirm against a
finite-difference gradient and a dense grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np

Gradient = Callable[[np.ndarray], Tuple[float, np.ndarray]]


@dataclass(frozen=True)
class LbfgsResult:
    """Outcome of one L-BFGS run."""

    x: np.ndarray
    f: float
    g: np.ndarray
    iterations: int
    converged: bool


def minimise(fun: Gradient, x0: np.ndarray, memory: int = 18,
             max_iterations: int = 200, gtol: float = 1e-7,
             armijo: float = 1e-4, max_backtracks: int = 60) -> LbfgsResult:
    """Minimise ``fun`` from ``x0``, where ``fun`` returns ``(value, gradient)``."""
    x = np.asarray(x0, dtype=np.float64).copy()
    value, gradient = fun(x)
    history_s = []
    history_y = []
    converged = False
    iteration = 0
    for iteration in range(1, max_iterations + 1):
        if float(np.max(np.abs(gradient))) <= gtol:
            converged = True
            break
        direction = _two_loop(gradient, history_s, history_y)
        if not np.all(np.isfinite(direction)) or float(direction @ gradient) >= 0.0:
            direction = -gradient
            history_s.clear()
            history_y.clear()
        slope = float(gradient @ direction)
        step = 1.0
        accepted = False
        for _ in range(max_backtracks):
            candidate = x + step * direction
            candidate_value, candidate_gradient = fun(candidate)
            if np.isfinite(candidate_value) and candidate_value <= value + armijo * step * slope:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        delta_x = candidate - x
        delta_g = candidate_gradient - gradient
        if float(delta_x @ delta_g) > 1e-12:
            history_s.append(delta_x)
            history_y.append(delta_g)
            if len(history_s) > memory:
                history_s.pop(0)
                history_y.pop(0)
        x, value, gradient = candidate, candidate_value, candidate_gradient
    return LbfgsResult(x=x, f=float(value), g=gradient, iterations=iteration,
                       converged=converged)


def _two_loop(gradient: np.ndarray, history_s, history_y) -> np.ndarray:
    """The standard L-BFGS two-loop recursion."""
    if not history_s:
        return -gradient
    alpha = []
    q = gradient.copy()
    for s, y in zip(reversed(history_s), reversed(history_y)):
        rho = 1.0 / float(y @ s)
        a = rho * float(s @ q)
        alpha.append(a)
        q = q - a * y
    s_first, y_first = history_s[0], history_y[0]
    gamma = float(s_first @ y_first) / float(y_first @ y_first)
    r = gamma * q
    for (s, y), a in zip(zip(history_s, history_y), reversed(alpha)):
        rho = 1.0 / float(y @ s)
        beta = rho * float(y @ r)
        r = r + (a - beta) * s
    return -r
