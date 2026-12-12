#!/usr/bin/env python3
"""MPCC with the convex corridor as hard constraints, solved by HPIPM.

Smoothness matters here as much as tracking: the planner output has sharp corners
and a controller that chases them produces jerky commands. The model therefore
carries the acceleration as a state and takes the jerk as its input, so both the
acceleration and the change of acceleration are priced:

    x = [p_x, p_y, v_x, v_y, a_x, a_y],   u = [j_x, j_y]
    p' = v,  v' = a,  a' = j                          (exact for a cubic per step)
    p_{k+1} = p_k + dt v_k + dt^2/2 a_k
    v_{k+1} = v_k + dt a_k
    a_{k+1} = a_k + dt j_k

Stage cost: contour and lag error against the path, a speed term along the tangent,
weight_accel ||a||^2 and weight_jerk ||j||^2. Box bounds: |v| <= v_max,
|a| <= a_max, |j| <= jerk_max. The corridor enters as A_k p_k <= b_k on the
position block only, one region per prediction step.

The command sent to PX4 is the predicted velocity after one step, x_opt[2:4, 1],
because that is what its velocity loop tracks.

HPIPM needs a constant constraint count per stage, so the corridor rows are padded
to the widest region with non-binding zero rows. If a corridor makes the QP
infeasible the solve is retried without it and the caller is told, so the vehicle
degrades to plain path tracking instead of losing the command.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    from hpipm_python import (hpipm_ocp_qp, hpipm_ocp_qp_dim, hpipm_ocp_qp_sol,
                              hpipm_ocp_qp_solver, hpipm_ocp_qp_solver_arg)
except ImportError as exc:  # pragma: no cover - environment guard
    raise ImportError("hpipm_python is required for the HPIPM MPCC; install it or use "
                      "mpcc_core.MpccController instead") from exc

from mpcc_core import ArcLengthPath, MpccConfig

NX = 6
NU = 2
CORRIDOR_DROPPED = -1.0
"""Reported relaxation when even the loosest corridor was infeasible."""


@dataclass
class Corridor:
    """Per-sample convex regions along the path, in the same units as the path."""

    arc_length: np.ndarray
    normals: List[np.ndarray]
    biases: List[np.ndarray]
    margin_m: float = 0.10

    @classmethod
    def from_json(cls, payload: dict) -> "Corridor":
        regions = payload["regions"]
        arc = np.asarray(payload["arc_length"], dtype=np.float64)
        normals = [np.asarray(region["A"], dtype=np.float64).reshape(-1, 2) for region in regions]
        biases = [np.asarray(region["bias"], dtype=np.float64).reshape(-1) for region in regions]
        if not (len(arc) == len(normals) == len(biases)):
            raise ValueError("arc_length, normals and biases must have the same length")
        return cls(arc_length=arc, normals=normals, biases=biases,
                   margin_m=float(payload.get("margin_m", 0.10)))

    @classmethod
    def from_file(cls, path: str | Path) -> "Corridor":
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def widest(self) -> int:
        return max(len(bias) for bias in self.biases)

    def at(self, s: float) -> Tuple[np.ndarray, np.ndarray]:
        index = int(np.clip(np.searchsorted(self.arc_length, float(s)), 0,
                            len(self.arc_length) - 1))
        return self.normals[index], self.biases[index]

    def to_json(self) -> dict:
        return {"arc_length": [float(v) for v in self.arc_length],
                "regions": [{"A": np.asarray(A).round(6).tolist(),
                             "bias": np.asarray(b).round(6).tolist()}
                            for A, b in zip(self.normals, self.biases)],
                "margin_m": float(self.margin_m)}


class HpipmMpccController:
    """HPIPM-backed MPCC. One instance per vehicle, step() at the control rate."""

    def __init__(self, path: ArcLengthPath, config: MpccConfig = None,
                 corridor: Optional[Corridor] = None) -> None:
        self.path = path
        self.config = config or MpccConfig()
        self.corridor = corridor
        self._solver = None
        self._problem = None
        self._solution = None
        self._width = 0
        self._warm_start: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._progress = 0.0
        self._acceleration = np.zeros(2)
        self._last_command: Optional[np.ndarray] = None
        self._transition_steps = 0
        self._stage_progress = np.zeros(int(self.config.horizon) + 1)
        self._advance_speed = float(self.config.cruise_speed)
        self._prediction_violation = 0.0
        self._corridor_relax = 0.0
        self._last_prediction = np.zeros((2, int(self.config.horizon) + 1))

    # -- public ---------------------------------------------------------------
    def adopt_state(self, other: "HpipmMpccController", measured_speed: float) -> None:
        """Continue from another controller after a path swap.

        The acceleration state is what decides the next commanded velocity
        (v_1 = v_0 + dt a_0), so it has to survive the swap; taken from the previous
        plan it keeps the loop's momentum instead of restarting from zero.
        """
        cfg = self.config
        self._acceleration = np.array(other._acceleration, dtype=np.float64)
        if other._last_command is not None:
            self._last_command = np.array(other._last_command, dtype=np.float64)
        self._transition_steps = max(int(round(float(cfg.transition_s) / float(cfg.dt))), 0)
        self._advance_speed = max(float(measured_speed),
                                  0.25 * float(cfg.cruise_speed))

    def set_config(self, config: MpccConfig) -> None:
        """Swap the tuning. The solver is rebuilt because the box bounds are baked in."""
        self.config = config
        self._solver = None

    def set_corridor(self, corridor: Optional[Corridor]) -> None:
        if corridor is not None and abs(corridor.arc_length[-1] - self.path.length) > 1e-6:
            scale = self.path.length / corridor.arc_length[-1]
            corridor = Corridor(arc_length=corridor.arc_length * scale,
                                normals=corridor.normals, biases=corridor.biases,
                                margin_m=corridor.margin_m)
        self.corridor = corridor
        self._solver = None

    def step(self, position, velocity, s_prev: float, yaw: float = 0.0,
             acceleration=None) -> dict:
        cfg = self.config
        position = np.asarray(position, dtype=np.float64).reshape(2)
        velocity = np.asarray(velocity, dtype=np.float64).reshape(2)
        if acceleration is not None:
            self._acceleration = np.asarray(acceleration, dtype=np.float64).reshape(2)
        s_now, _ = self.path.project(position, s_prev, cfg.project_window_m)
        self._progress = s_now

        reference = self._reference(s_now, float(np.linalg.norm(velocity)))
        x_opt, u_opt, status, used_corridor = self._solve(position, velocity, reference)
        self._acceleration = x_opt[4:6, 1]

        command = x_opt[2:4, 1]
        if cfg.lag_tau > 0.0:
            # the vehicle closes only part of the velocity gap per step, so invert the
            # lag to make the planned velocity actually arrive one step later
            gain = (cfg.dt / cfg.lag_tau) / (1.0 + cfg.dt / cfg.lag_tau)
            command = velocity + (command - velocity) / gain
        # right after a hand-over the command is rate limited, then the loop is left
        # alone: clamping steady flight would fight the corner anticipation in the plan
        if self._transition_steps > 0 and self._last_command is not None:
            limit = float(cfg.command_rate_max if cfg.command_rate_max is not None
                          else cfg.accel_max)
            max_delta = limit * float(cfg.dt)
            delta = command - self._last_command
            swing = float(np.linalg.norm(delta))
            if max_delta > 0.0 and swing > max_delta:
                command = self._last_command + delta * (max_delta / swing)
            self._transition_steps -= 1
        speed = float(np.linalg.norm(command))
        if speed > cfg.speed_max:
            command = command * (cfg.speed_max / speed)
        self._last_command = np.array(command, dtype=np.float64)

        predicted = position + cfg.dt * command
        s_next, _ = self.path.project(predicted, s_now, cfg.project_window_m)
        _, tangent, normal = self.path.pose(s_next)
        heading = float(np.arctan2(tangent[1], tangent[0]))
        yaw_error = float(np.arctan2(np.sin(heading - yaw), np.cos(heading - yaw)))
        offset = position - self.path.pose(s_now)[0]
        return {"velocity": command, "yaw": heading,
                "yaw_rate": float(np.clip(1.5 * yaw_error, -1.0, 1.0)),
                "s": s_next, "speed": float(np.linalg.norm(command)),
                "acceleration": np.array(self._acceleration, dtype=np.float64),
                "contour_error": float(np.dot(offset, normal)),
                "lag_error": float(np.dot(offset, tangent)),
                "path_remaining": float(self.path.length - s_now),
                "hpipm_status": int(status),
                "corridor_active": bool(used_corridor),
                "corridor_relax_m": float(self._corridor_relax),
                "advance_speed": float(self._advance_speed),
                "prediction_violation": float(self._prediction_violation)}

    # -- problem --------------------------------------------------------------
    def _reference(self, s_now: float, speed_hint: float) -> np.ndarray:
        cfg = self.config
        blend = float(np.clip(getattr(cfg, "reference_blend", 1.0), 0.0, 1.0))
        advance = blend * cfg.cruise_speed + (1.0 - blend) * speed_hint
        advance = float(np.clip(advance, 0.6 * cfg.cruise_speed, cfg.cruise_speed))
        # a corner has to be taken slower than cruise, so the advance is capped by what
        # the acceleration budget can turn at anywhere inside the look-ahead window
        advance = min(advance, self._curvature_speed_limit(s_now))
        # the look-ahead minimum is piecewise constant, so it jumps when a corner enters
        # or leaves the window; slew limit it to keep the reference speed continuous
        slew = float(cfg.advance_rate_max) * float(cfg.dt)
        advance = float(np.clip(advance, float(self._advance_speed) - slew,
                                float(self._advance_speed) + slew))
        advance = max(advance, 0.25 * float(cfg.cruise_speed))
        reference = np.zeros((cfg.horizon + 1, NX))
        self._stage_progress = np.zeros(cfg.horizon + 1)
        progress = s_now
        for k in range(cfg.horizon + 1):
            point, tangent, _ = self.path.pose(progress)
            reference[k, 0:2] = point
            reference[k, 2:4] = advance * tangent
            self._stage_progress[k] = progress
            progress = min(progress + cfg.dt * advance, self.path.length)
        self._advance_speed = advance
        return reference

    def _curvature_speed_limit(self, s_now: float) -> float:
        """Fastest reference advance the path curvature allows within one horizon.

        Curvature comes from the turn of the tangent over a fixed arc window, which
        averages out the sub-step corners of a densely sampled polyline. The limit is
        the slowest value over the look-ahead so a corner is anticipated, not discovered.
        """
        cfg = self.config
        budget = float(cfg.accel_max) * float(cfg.curvature_accel_fraction)
        if budget <= 0.0:
            return float(cfg.speed_max)
        span = min(float(cfg.horizon) * float(cfg.dt) * float(cfg.cruise_speed),
                   max(float(self.path.length) - float(s_now), 0.0))
        window = max(int(round(float(cfg.curvature_window_m) / max(self.path.ds, 1e-6))), 1)
        slowest = float("inf")
        for station in np.linspace(float(s_now), float(s_now) + span, 33):
            index = self.path.index_of(float(station))
            ahead = min(index + window, len(self.path.s) - 1)
            if ahead <= index:
                continue
            t0, t1 = self.path.tangent[index], self.path.tangent[ahead]
            turn = abs(math.atan2(float(t0[0] * t1[1] - t0[1] * t1[0]), float(t0 @ t1)))
            curvature = turn / max(float(self.path.s[ahead] - self.path.s[index]), 1e-6)
            if curvature <= 1e-6:
                continue
            slowest = min(slowest, math.sqrt(budget / curvature))
        if not math.isfinite(slowest):
            return float(cfg.speed_max)
        return max(slowest, 0.25 * float(cfg.cruise_speed))

    def _stage_cost(self, reference: np.ndarray):
        cfg = self.config
        weights, offsets = [], []
        for k in range(cfg.horizon + 1):
            stage_progress = float(self._stage_progress[k])
            point, tangent, normal = self.path.pose(stage_progress)
            Q = np.zeros((NX, NX))
            Q[0:2, 0:2] = (cfg.weight_contour * np.outer(normal, normal)
                           + cfg.weight_lag * np.outer(tangent, tangent))
            Q[2:4, 2:4] = cfg.weight_speed * np.outer(tangent, tangent)
            Q[4:6, 4:6] = cfg.weight_accel * np.eye(2)
            # progress is rewarded instead of pinned to a speed target, so the solver
            # picks whatever speed the corridor and the effort costs allow
            offset = -Q @ reference[k]
            offset[2:4] -= cfg.weight_progress * tangent
            margin_q, margin_offset = self._margin_terms(stage_progress, point)
            Q += margin_q
            offset += margin_offset
            if k == cfg.horizon:
                # progress has to be committed by the end of the horizon, so only the
                # tracking blocks grow: scaling the acceleration block would pin the
                # terminal acceleration near zero and cancel the same push
                Q[0:4, 0:4] *= float(cfg.terminal_scale)
                offset[0:4] *= float(cfg.terminal_scale)
            weights.append(Q)
            offsets.append(offset)
        return weights, offsets

    def _margin_terms(self, stage_progress: float,
                      point: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Soft cost that keeps the path off the corridor wall.

        The corridor stays a hard constraint. This only prices the part of the margin
        band the nominal point has already eaten, through a Gauss-Newton model of a
        squared hinge anchored at the path point, so the stage cost stays quadratic.
        """
        cfg = self.config
        Q = np.zeros((NX, NX))
        offset = np.zeros(NX)
        if self.corridor is None or cfg.weight_margin <= 0.0:
            return Q, offset
        band = float(cfg.margin_soft_m)
        normals, biases = self.corridor.at(stage_progress)
        for normal, bias in zip(normals, biases):
            eaten = band + float(normal @ point) - float(bias)
            if eaten <= 0.0:
                continue
            block = 2.0 * cfg.weight_margin * np.outer(normal, normal)
            Q[0:2, 0:2] += block
            # the hinge is linearised at the path point, so the linear term has to carry
            # the same anchor: without -block @ point the quadratic is centred on the
            # coordinate origin and drags the vehicle there
            offset[0:2] += 2.0 * cfg.weight_margin * eaten * normal - block @ point
        return Q, offset

    def _build(self) -> None:
        cfg = self.config
        horizon = int(cfg.horizon)
        width = self.corridor.widest if self.corridor is not None else 0
        dims = hpipm_ocp_qp_dim(horizon)
        dims.set("nx", NX, 0, horizon)
        dims.set("nu", NU, 0, horizon - 1)
        dims.set("nbx", NX, 0, horizon)
        dims.set("nbu", NU, 0, horizon - 1)
        dims.set("ng", width, 0, horizon)
        problem = hpipm_ocp_qp(dims)
        solution = hpipm_ocp_qp_sol(dims)
        arguments = hpipm_ocp_qp_solver_arg(dims, "speed_abs")
        arguments.set("mu0", 10.0)
        arguments.set("iter_max", 60)
        for key in ("tol_stat", "tol_eq", "tol_ineq", "tol_comp"):
            arguments.set(key, 1e-6)
        solver = hpipm_ocp_qp_solver(dims, arguments)
        self._solver, self._problem, self._solution = solver, problem, solution
        self._width = width

        dt = cfg.dt
        A = np.zeros((NX, NX))
        A[0:2, 0:2] = np.eye(2)
        A[0:2, 2:4] = dt * np.eye(2)
        A[0:2, 4:6] = 0.5 * dt * dt * np.eye(2)
        A[2:4, 2:4] = np.eye(2)
        A[2:4, 4:6] = dt * np.eye(2)
        A[4:6, 4:6] = np.eye(2)
        B = np.zeros((NX, NU))
        B[4:6, 0:2] = dt * np.eye(2)

        for k in range(horizon + 1):
            if k < horizon:
                problem.set("A", A, k)
                problem.set("B", B, k)
                problem.set("b", np.zeros((NX, 1)), k)
                problem.set("R", cfg.weight_jerk * np.eye(NU), k)
                problem.set("r", np.zeros((NU, 1)), k)
                problem.set("Jbu", np.eye(NU), k)
                problem.set("lbu", -cfg.jerk_max * np.ones((NU, 1)), k)
                problem.set("ubu", cfg.jerk_max * np.ones((NU, 1)), k)
            if k > 0:
                problem.set("Jbx", np.eye(NX), k)
                problem.set("lbx", np.array([-1e5, -1e5, -cfg.speed_max, -cfg.speed_max,
                                             -cfg.accel_max, -cfg.accel_max]).reshape(-1, 1), k)
                problem.set("ubx", np.array([1e5, 1e5, cfg.speed_max, cfg.speed_max,
                                             cfg.accel_max, cfg.accel_max]).reshape(-1, 1), k)

    def _write_corridor(self, relax: float = 0.0) -> None:
        width = self._width
        for k in range(self.config.horizon + 1):
            # stage 0 is the measured state, pinned by an equality constraint, so a
            # corridor row there cannot be moved by the solver and only makes the whole
            # problem infeasible as soon as the vehicle sits slightly outside
            if self.corridor is None or width == 0 or k == 0:
                if width:
                    self._problem.set("C", np.zeros((width, NX)), k)
                    self._problem.set("D", np.zeros((width, NU)), k)
                    self._problem.set("lg", -1e5 * np.ones((width, 1)), k)
                    self._problem.set("ug", 1e5 * np.ones((width, 1)), k)
                continue
            normals, biases = self.corridor.at(self._stage_progress[k])
            count = len(biases)
            C = np.zeros((width, NX))
            C[:count, 0:2] = normals
            g = np.full((width, 1), 1e5)
            g[:count, 0] = biases - self.corridor.margin_m + relax
            self._problem.set("C", C, k)
            self._problem.set("D", np.zeros((width, NU)), k)
            self._problem.set("lg", -1e5 * np.ones((width, 1)), k)
            self._problem.set("ug", g, k)

    def _solve(self, position, velocity, reference):
        cfg = self.config
        if self._solver is None:
            self._build()
        initial = np.concatenate([position, velocity, self._acceleration]).reshape(-1, 1)
        self._problem.set("Jbx", np.eye(NX), 0)
        self._problem.set("lbx", initial, 0)
        self._problem.set("ubx", initial, 0)

        weights, offsets = self._stage_cost(reference)
        for k in range(cfg.horizon + 1):
            self._problem.set("Q", weights[k], k)
            self._problem.set("q", offsets[k].reshape(-1, 1), k)
            guess = (self._warm_start[0][:, k].reshape(-1, 1) if self._warm_start is not None
                     else np.zeros((NX, 1)))
            self._solution.set("x", guess, k)
            if k < cfg.horizon:
                u_guess = (self._warm_start[1][:, k].reshape(-1, 1)
                           if self._warm_start is not None else np.zeros((NU, 1)))
                self._solution.set("u", u_guess, k)

        used_corridor = self.corridor is not None
        relaxed = 0.0
        if used_corridor:
            status = 1
            for level in cfg.corridor_relax_steps:
                self._write_corridor(float(level))
                status = self._run()
                if status == 0:
                    relaxed = float(level)
                    break
        else:
            self._write_corridor(0.0)
            status = self._run()
        if status != 0 and used_corridor:
            # every relaxation level failed, so drop the corridor as a last resort and
            # report it instead of pretending the constraint held
            self.corridor_backup = self.corridor
            self.corridor = None
            self._write_corridor(0.0)
            status = self._run()
            self.corridor = self.corridor_backup
            used_corridor = False
            relaxed = CORRIDOR_DROPPED

        x_opt = np.array([self._solution.get("x", k).flatten() for k in range(cfg.horizon + 1)]).T
        u_opt = np.array([self._solution.get("u", k).flatten() for k in range(cfg.horizon)]).T
        self._corridor_relax = relaxed
        self._prediction_violation = (self._prediction_corridor_violation(x_opt)
                                      if used_corridor else 0.0)
        self._last_prediction = np.array(x_opt[0:2, :], dtype=np.float64)
        self._warm_start = (np.hstack([x_opt[:, 1:], x_opt[:, -1:]]),
                            np.hstack([u_opt[:, 1:], u_opt[:, -1:]]))
        return x_opt, u_opt, status, used_corridor

    def last_prediction(self) -> np.ndarray:
        """Predicted positions of the last solve, shape (2, horizon + 1)."""
        return self._last_prediction

    def _prediction_corridor_violation(self, states: np.ndarray) -> float:
        if self.corridor is None:
            return 0.0
        worst = -np.inf
        for k in range(1, self.config.horizon + 1):
            normals, biases = self.corridor.at(self._stage_progress[k])
            worst = max(worst, float((normals @ states[0:2, k] - biases
                                      + self.corridor.margin_m).max()))
        return worst

    def _run(self) -> int:
        self._solver.solve(self._problem, self._solution)
        return int(self._solver.get("status"))
