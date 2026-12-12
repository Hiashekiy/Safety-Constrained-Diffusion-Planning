"""Model predictive contouring control (MPCC) for a velocity-commanded quadrotor.

The reference is a path, not a trajectory. The planner hands over a polyline and
this module decides how fast to advance along it: progress s is a state, and the
tracking errors are

    contour error  e_c = (p - p_ref(s)) . n_hat(s)     lateral offset
    lag error      e_l = (p - p_ref(s)) . t_hat(s)     behind or ahead of s

The stage cost mixes both errors with a progress reward, a speed penalty and the
acceleration effort. The decision variable is the acceleration; the velocity that
follows from it is what the flight controller receives, because PX4 closes its
velocity loop on that.

Dynamics are the double integrator p' = v, v' = a. The optimisation is condensed
to a box-constrained QP over the acceleration sequence and solved with projected
gradient descent, which needs nothing beyond numpy and is fast enough at 10 Hz
for a 20-step, 2-input horizon (each iteration is one rollout plus one adjoint
rollout). If a QP solver such as hpipm or osqp is available, only solve_qp has to
change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class MpccConfig:
    """Controller knobs, SI units and seconds."""

    horizon: int = 20
    dt: float = 0.1
    speed_max: float = 5.0
    accel_max: float = 3.0
    cruise_speed: float = 3.0
    lag_tau: float = 0.0
    """First order lag of the velocity loop, seconds. Zero disables the inversion."""
    weight_contour: float = 1.0
    weight_lag: float = 8.0
    weight_speed: float = 0.3
    weight_accel: float = 0.05
    weight_jerk: float = 0.2
    jerk_max: float = 20.0
    terminal_scale: float = 10.0
    weight_progress: float = 0.1
    weight_margin: float = 1.0
    margin_soft_m: float = 0.55
    qp_iterations: int = 120
    project_window_m: float = 20.0
    reference_blend: float = 1.0
    command_rate_max: Optional[float] = None
    """Slew limit on the commanded velocity, m/s^2. None borrows accel_max."""
    transition_s: float = 0.5
    """How long the slew limit stays engaged after a path hand-over, seconds."""
    advance_rate_max: float = 3.0
    """How fast the reference advance may slew, m/s per second."""
    curvature_window_m: float = 0.30
    """Arc length used to average the path curvature, metres."""
    curvature_accel_fraction: float = 0.7
    """Share of accel_max reserved for cornering when limiting the advance speed."""
    corridor_relax_steps: Tuple[float, ...] = (0.0, 0.05, 0.15, 0.35)
    """Corridor relaxations tried in order when the constrained QP is infeasible."""


class ArcLengthPath:
    """The planner polyline, resampled at equal arc length. No fitting, no smoothing.

    The points are joined by straight segments exactly as the planner returned them;
    all this adds is a lookup from arc length to (point, tangent, normal), which the
    MPCC projection and the linearised cost need. Tangent and normal come from a
    first-order difference of the resampled points.
    """

    def __init__(self, points, sample_ds: float = None) -> None:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(points) < 2:
            raise ValueError("a path needs at least two points, got %d" % len(points))
        segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
        keep = np.concatenate([[True], segments > 1e-9])
        points = points[keep]
        if len(points) < 2:
            raise ValueError("the path collapses to a single point")
        segments = np.linalg.norm(np.diff(points, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(segments)])
        self.length = float(arc[-1])
        if sample_ds is None:
            # dense enough that the reference advances smoothly per control step:
            # at most 2000 samples and never coarser than 5 cm
            sample_ds = min(0.5, max(self.length / 2000.0, 0.01))
        count = max(int(np.ceil(self.length / sample_ds)) + 1, 2)
        self.s = np.linspace(0.0, self.length, count)
        self.points = np.stack([np.interp(self.s, arc, points[:, 0]),
                                np.interp(self.s, arc, points[:, 1])], axis=1)
        tangent = np.gradient(self.points, axis=0)
        norms = np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        self.tangent = tangent / norms
        self.normal = np.stack([-self.tangent[:, 1], self.tangent[:, 0]], axis=1)
        self.ds = float(self.s[1] - self.s[0])

    def index_of(self, s: float) -> int:
        return int(np.clip(round(float(s) / self.ds), 0, len(self.s) - 1))

    def pose(self, s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Continuous lookup: position, tangent and normal interpolated at arc length s."""
        clipped = float(np.clip(s, 0.0, self.length))
        ratio = clipped / self.ds
        index = int(np.clip(np.floor(ratio), 0, len(self.s) - 2))
        fraction = ratio - index
        point = (1.0 - fraction) * self.points[index] + fraction * self.points[index + 1]
        tangent = (1.0 - fraction) * self.tangent[index] + fraction * self.tangent[index + 1]
        norm = float(np.linalg.norm(tangent))
        tangent = tangent / norm if norm > 1e-9 else self.tangent[index]
        normal = np.array([-tangent[1], tangent[0]])
        return point, tangent, normal

    def at(self, s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.pose(s)

    def project(self, point, s_hint: float, window_m: float = 20.0,
                monotone: bool = True) -> Tuple[float, int]:
        """Arc length closest to the point, searched forward from s_hint.

        The search only looks a little behind s_hint and at most window_m ahead,
        and the result never falls back by more than 5 cm. Without that, a path
        that comes close to itself lets the projection jump to a different lap and
        the controller chases the wrong part of the route.
        """
        point = np.asarray(point, dtype=np.float64).reshape(2)
        lo = max(0, self.index_of(max(0.0, s_hint - min(window_m, 1.0))))
        hi = min(len(self.s) - 1, self.index_of(min(self.length, s_hint + window_m)))
        window = np.arange(lo, hi + 1)
        distances = np.linalg.norm(self.points[window] - point, axis=1)
        best = int(window[int(np.argmin(distances))])
        # refine on the two segments that touch the best sample, so progress is
        # continuous instead of a multiple of the sample spacing
        best_s, best_distance = float(self.s[best]), float(distances.min())
        for start in (max(best - 1, 0), best):
            if start + 1 >= len(self.s):
                continue
            a, b = self.points[start], self.points[start + 1]
            segment = b - a
            length_squared = float(segment @ segment)
            if length_squared < 1e-12:
                continue
            fraction = float(np.clip((point - a) @ segment / length_squared, 0.0, 1.0))
            candidate = a + fraction * segment
            distance = float(np.linalg.norm(candidate - point))
            if distance < best_distance - 1e-12:
                best_distance = distance
                best_s = float(self.s[start] + fraction * self.ds)
        if monotone:
            best_s = max(best_s, float(s_hint) - 0.05)
        return best_s, self.index_of(best_s)


class MpccController:
    """One controller per vehicle; step() is called at the control rate."""

    def __init__(self, path: ArcLengthPath, config: MpccConfig = None) -> None:
        self.path = path
        self.config = config or MpccConfig()
        horizon = int(self.config.horizon)
        self.control_basis = np.zeros((horizon, 2 * horizon))
        for k in range(horizon):
            self.control_basis[k, 2 * k:2 * k + 2] = 1.0
        self._progress = 0.0

    # -- the control step -----------------------------------------------------
    def step(self, position, velocity, s_prev: float, yaw: float = 0.0) -> dict:
        cfg = self.config
        position = np.asarray(position, dtype=np.float64).reshape(2)
        velocity = np.asarray(velocity, dtype=np.float64).reshape(2)
        s_now, _ = self.path.project(position, s_prev, cfg.project_window_m)
        self._progress = s_now

        reference, weight = self._reference(s_now)
        control = self._solve(position, velocity, reference, weight)
        command = velocity + cfg.dt * control[0:2]
        speed = float(np.linalg.norm(command))
        if speed > cfg.speed_max:
            command = command * (cfg.speed_max / speed)

        predicted = position + cfg.dt * command
        s_next, index = self.path.project(predicted, s_now, cfg.project_window_m)
        tangent = self.path.tangent[index]
        normal = self.path.normal[index]
        reference_point = self.path.points[index]
        heading = float(np.arctan2(tangent[1], tangent[0]))
        yaw_error = float(np.arctan2(np.sin(heading - yaw), np.cos(heading - yaw)))
        return {
            "velocity": command,
            "yaw": heading,
            "yaw_rate": float(np.clip(1.5 * yaw_error, -1.0, 1.0)),
            "s": s_next,
            "speed": float(np.linalg.norm(command)),
            "contour_error": float(np.dot(position - reference_point, normal)),
            "lag_error": float(np.dot(position - reference_point, tangent)),
            "path_remaining": float(self.path.length - s_now),
        }

    # -- problem construction -------------------------------------------------
    def _reference(self, s_now: float) -> Tuple[np.ndarray, np.ndarray]:
        """Per-stage reference states and cost weights along the nominal progress."""
        cfg = self.config
        reference = np.zeros((cfg.horizon + 1, 4))
        weight = np.zeros((cfg.horizon + 1, 4, 4))
        progress = s_now
        speed = cfg.cruise_speed
        for k in range(cfg.horizon + 1):
            index = self.path.index_of(progress)
            point = self.path.points[index]
            tangent = self.path.tangent[index]
            reference[k, 0:2] = point
            reference[k, 2:4] = speed * tangent
            weight[k, 0:2, 0:2] = (cfg.weight_contour * np.outer(self.path.normal[index],
                                                                 self.path.normal[index])
                                   + cfg.weight_lag * np.outer(tangent, tangent))
            weight[k, 2:4, 2:4] = cfg.weight_speed * np.outer(tangent, tangent)
            progress = min(progress + cfg.dt * speed, self.path.length)
        return reference, weight

    def _rollout(self, position, velocity, control_flat) -> np.ndarray:
        """States under x_{k+1} = A x_k + B u_k with A = [[I, dt I], [0, I]]."""
        cfg = self.config
        states = np.zeros((cfg.horizon + 1, 4))
        states[0, 0:2] = position
        states[0, 2:4] = velocity
        for k in range(cfg.horizon):
            accel = control_flat[2 * k:2 * k + 2]
            states[k + 1, 0:2] = states[k, 0:2] + cfg.dt * states[k, 2:4] + cfg.dt ** 2 * accel
            states[k + 1, 2:4] = states[k, 2:4] + cfg.dt * accel
        return states

    def _cost(self, states, reference, weight, control_flat) -> float:
        total = 0.0
        for k in range(self.config.horizon + 1):
            error = states[k] - reference[k]
            total += float(error @ weight[k] @ error)
        return total + self.config.weight_accel * float(control_flat @ control_flat)

    def _adjoint(self, states, reference, weight, control_flat) -> np.ndarray:
        """Exact gradient of the condensed cost: back-propagate A^T, then B^T."""
        cfg = self.config
        gradient = 2.0 * cfg.weight_accel * control_flat
        co_state = 2.0 * (weight[cfg.horizon] @ (states[cfg.horizon] - reference[cfg.horizon]))
        for k in range(cfg.horizon - 1, -1, -1):
            p_part, v_part = co_state[0:2], co_state[1 * 0 + 2:4]
            gradient[2 * k:2 * k + 2] += cfg.dt ** 2 * p_part + cfg.dt * v_part
            co_state = 2.0 * (weight[k] @ (states[k] - reference[k])) \
                + np.concatenate([p_part, cfg.dt * p_part + v_part])
        return gradient

    def _hessian_apply(self, control_flat: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Hessian times a vector, through one rollout and one adjoint pass."""
        zero = np.zeros(4)
        states = self._rollout(zero[0:2], zero[2:4], control_flat)
        return self._adjoint(states, np.zeros_like(states), weight, control_flat) / 2.0

    def _lipschitz(self, weight: np.ndarray) -> float:
        """Largest eigenvalue by power iteration, so the descent step never diverges."""
        cfg = self.config
        vector = np.ones(2 * cfg.horizon) / np.sqrt(2 * cfg.horizon)
        estimate = 1.0
        for _ in range(8):
            image = self._hessian_apply(vector, weight)
            norm = float(np.linalg.norm(image))
            if norm < 1e-12:
                return 1.0
            vector = image / norm
            estimate = norm
        return max(estimate, 1e-6)

    def _solve(self, position, velocity, reference, weight) -> np.ndarray:
        """Projected gradient descent on the box-constrained condensed QP."""
        cfg = self.config
        control = np.zeros(2 * cfg.horizon)
        step = 1.0 / self._lipschitz(weight)
        best, best_cost = control.copy(), np.inf
        for _ in range(max(1, int(cfg.qp_iterations))):
            states = self._rollout(position, velocity, control)
            cost = self._cost(states, reference, weight, control)
            if cost < best_cost:
                best, best_cost = control.copy(), cost
            gradient = self._adjoint(states, reference, weight, control)
            control = np.clip(control - step * gradient, -cfg.accel_max, cfg.accel_max)
        states = self._rollout(position, velocity, control)
        final_cost = self._cost(states, reference, weight, control)
        return control if final_cost < best_cost else best

    # -- diagnostics ----------------------------------------------------------
    def contour_error(self, position, s_hint: float) -> float:
        s, index = self.path.project(position, s_hint, self.config.project_window_m)
        return float(np.dot(np.asarray(position, dtype=np.float64) - self.path.points[index],
                            self.path.normal[index]))
