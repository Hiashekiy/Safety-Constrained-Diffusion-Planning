"""HPIPM assembly for the tracking and hold QPs (sections 4 and 7.1).

The module imports ``hpipm_python`` lazily so that the rest of the package
stays importable on machines without the native solver.  Every solve is
followed by an independent verification pass: dynamics residual, hard input
limits, corridor faces and the continuous time interval check.  A solution is
only reported as valid when all of them hold.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .path import (
    NormalizedCorridor,
    NormalizedRegion,
    Polyline,
    RegionPlan,
    interval_violation,
)
from .types import ControllerConfig, Reason

_SOLVER_MODE = "balance"
_BIG = 1.0e5
_MODULE = None
_WARM_PROBE: Optional[bool] = None
class SolverUnavailable(RuntimeError):
    """Raised when the HPIPM python bindings cannot be imported."""


def hpipm_module():
    global _MODULE
    if _MODULE is None:
        try:
            # ``hpipm_python`` re-exports the wrapper classes from ``common``;
            # there is no ``hpipm_python.hpipm`` submodule.
            import hpipm_python as module  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on host
            raise SolverUnavailable(f"hpipm_python is unavailable: {exc}") from exc
        _MODULE = module
    return _MODULE


def warm_start_supported() -> bool:
    """Probe once whether the binding really accepts ``warm_start``."""

    global _WARM_PROBE
    if _WARM_PROBE is None:
        try:
            module = hpipm_module()
            dim = module.hpipm_ocp_qp_dim(1)
            dim.set("nx", 8, 0, 1)
            dim.set("nu", 3, 0, 0)
            arg = _new_arg(module, dim)
            arg.set("warm_start", 1)
            _WARM_PROBE = True
        except Exception:
            _WARM_PROBE = False
    return bool(_WARM_PROBE)


def _new_arg(module, dim):
    """Create the IPM argument block of the installed ``hpipm_python`` binding."""

    return module.hpipm_ocp_qp_solver_arg(dim, _SOLVER_MODE)


# ---------------------------------------------------------------------------
# reference / outcome containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TrackingReference:
    """Frozen nominal reference of one cycle (section 4.3)."""

    r: np.ndarray  # (N+1, 2)
    t: np.ndarray  # (N+1, 2)
    n: np.ndarray  # (N+1, 2)
    s: np.ndarray  # (N+1,)
    nu_des: np.ndarray  # (N+1,)

    @staticmethod
    def build(path: Polyline, s_bar: np.ndarray, stations: np.ndarray, V: np.ndarray) -> "TrackingReference":
        s_bar = np.asarray(s_bar, dtype=float)
        count = s_bar.size
        r = np.empty((count, 2))
        t = np.empty((count, 2))
        n = np.empty((count, 2))
        for k, s in enumerate(s_bar):
            r[k], t[k], n[k] = path.pose(float(s))
        nu_des = np.interp(s_bar, stations, V)
        return TrackingReference(r=r, t=t, n=n, s=s_bar, nu_des=nu_des)


@dataclass
class SolveOutcome:
    ok: bool
    reason: str
    detail: str = ""
    states: Optional[np.ndarray] = None
    inputs: Optional[np.ndarray] = None
    status: Optional[int] = None
    iterations: Optional[int] = None
    elapsed_ms: Optional[float] = None
    max_dynamics_residual: Optional[float] = None
    max_hard_residual: Optional[float] = None
    min_corridor_margin: Optional[float] = None
    linearization_distortion: Optional[float] = None
    branch_jump: bool = False
    nominal_s: Optional[np.ndarray] = None
    warm_started: bool = False


# ---------------------------------------------------------------------------
# shared assembly helpers
# ---------------------------------------------------------------------------


def _model(cfg: ControllerConfig) -> Tuple[np.ndarray, np.ndarray]:
    h, a, b, d, e = cfg.dt, cfg.alpha, cfg.b, cfg.d, cfg.e
    eye = np.eye(2)
    A = np.zeros((8, 8))
    A[0:2, 0:2] = eye
    A[0:2, 2:4] = d * eye
    A[0:2, 4:6] = e * eye
    A[2:4, 2:4] = a * eye
    A[2:4, 4:6] = b * eye
    A[4:6, 4:6] = eye
    A[6, 6] = 1.0
    A[6, 7] = h
    A[7, 7] = 1.0
    B = np.zeros((8, 3))
    B[0:2, 0:2] = e * eye
    B[2:4, 0:2] = b * eye
    # c_k = c_{k-1} + dc_k: the increment is a velocity step, not an
    # integrated ramp.  The stage cost divides dc by h so that the weight
    # still has the units of a time derivative.
    B[4:6, 0:2] = eye
    B[6, 2] = 0.5 * h * h
    B[7, 2] = h
    return A, B


def _model6(cfg: ControllerConfig) -> Tuple[np.ndarray, np.ndarray]:
    h, a, b, d, e = cfg.dt, cfg.alpha, cfg.b, cfg.d, cfg.e
    eye = np.eye(2)
    A = np.zeros((6, 6))
    A[0:2, 0:2] = eye
    A[0:2, 2:4] = d * eye
    A[0:2, 4:6] = e * eye
    A[2:4, 2:4] = a * eye
    A[2:4, 4:6] = b * eye
    A[4:6, 4:6] = eye
    B = np.zeros((6, 2))
    B[0:2, 0:2] = e * eye
    B[2:4, 0:2] = b * eye
    B[4:6, 0:2] = eye
    return A, B


def _facet_directions(cfg: ControllerConfig) -> Tuple[np.ndarray, float]:
    m = int(cfg.polygon_facets)
    angles = 2.0 * math.pi * np.arange(m) / m
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return directions, math.cos(math.pi / m)


def _add_term(
    Q: np.ndarray,
    q: np.ndarray,
    R: Optional[np.ndarray],
    S: Optional[np.ndarray],
    r: Optional[np.ndarray],
    weight: float,
    Ex: np.ndarray,
    Eu: Optional[np.ndarray],
    target: float,
) -> None:
    """Accumulate ``weight * ||Ex x + Eu u - target||^2``."""

    if weight <= 0.0:
        return
    Q += 2.0 * weight * np.outer(Ex, Ex)
    q -= 2.0 * weight * Ex * target
    if Eu is not None and R is not None and S is not None and r is not None:
        if np.any(Eu):
            R += 2.0 * weight * np.outer(Eu, Eu)
            S += 2.0 * weight * np.outer(Eu, Ex)
            r -= 2.0 * weight * Eu * target


def _write_dims(module, dim, nx: int, nu: int, ng: int, N: int) -> None:
    dim.set("nx", nx, 0, N)
    dim.set("nu", nu, 0, N - 1)
    dim.set("nbx", nx, 0, N)
    dim.set("nbu", nu, 0, N - 1)
    dim.set("ng", ng, 0, N)


def _new_solver(module, dim, cfg: ControllerConfig, use_warm_start: bool):
    arg = _new_arg(module, dim)
    arg.set("iter_max", int(cfg.solver_iter_max))
    arg.set("tol_stat", float(cfg.solver_tol))
    arg.set("tol_eq", float(cfg.solver_tol))
    arg.set("tol_ineq", float(cfg.solver_tol))
    arg.set("tol_comp", float(cfg.solver_tol))
    arg.set("tol_dual_gap", float(cfg.solver_tol))
    if use_warm_start:
        arg.set("warm_start", 1)
    return module.hpipm_ocp_qp_solver(dim, arg)


def _fill_input_rows(
    C: np.ndarray,
    D: np.ndarray,
    ug: np.ndarray,
    cfg: ControllerConfig,
    directions: np.ndarray,
    cos_facet: float,
    k: int,
    N: int,
) -> int:
    """Write command, rate and acceleration polygon rows; return next row.

    Rows are ``C u_k + D x_k <= ug`` where ``u_k = dc_k`` (the command
    increment) and the state command sits at ``4:6``: the next command is
    ``c_{k+1} = c_k + dc_k``.
    """

    m = directions.shape[0]
    row = 0
    c_scale = cfg.c_max * cos_facet
    rate_scale = cfg.dt * cfg.r_max * cos_facet
    accel_scale = cfg.tau * cfg.a_max * cos_facet
    C[row : row + m, 0:2] = directions
    D[row : row + m, 4:6] = directions
    ug[row : row + m] = c_scale
    row += m
    C[row : row + m, 0:2] = directions
    ug[row : row + m] = rate_scale
    row += m
    C[row : row + m, 0:2] = directions
    D[row : row + m, 2:4] = -directions
    D[row : row + m, 4:6] = directions
    ug[row : row + m] = accel_scale
    row += m
    return row


def _fill_velocity_rows(
    D: np.ndarray,
    ug: np.ndarray,
    cfg: ControllerConfig,
    directions: np.ndarray,
    cos_facet: float,
    start_row: int,
) -> int:
    m = directions.shape[0]
    D[start_row : start_row + m, 2:4] = directions
    ug[start_row : start_row + m] = cfg.v_max * cos_facet
    return start_row + m


def _fill_corridor_rows(
    D: np.ndarray,
    ug: np.ndarray,
    corridor: NormalizedCorridor,
    region_ids: Sequence[int],
    start_row: int,
) -> int:
    row = start_row
    for region_id in region_ids:
        region = corridor.regions[region_id]
        size = region.size
        D[row : row + size, 0:2] = region.A
        ug[row : row + size] = region.bias
        row += size
    return row


def _read_solution(sol, nx: int, nu: int, N: int) -> Tuple[np.ndarray, np.ndarray]:
    states = np.empty((nx, N + 1))
    for k in range(N + 1):
        states[:, k] = np.asarray(sol.get("x", k), dtype=float).ravel()[:nx]
    inputs = np.empty((nu, N))
    for k in range(N):
        inputs[:, k] = np.asarray(sol.get("u", k), dtype=float).ravel()[:nu]
    return states, inputs


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


def _corridor_width(corridor: NormalizedCorridor, plan: RegionPlan) -> int:
    width = 1
    for ids in plan.stage_regions[1:]:
        width = max(width, sum(corridor.regions[i].size for i in ids))
    return width


def _workspace(module, nx, nu, ng, N, cfg, warm, cache):
    key = (nx, nu, ng, N, cfg, warm)
    if cache is not None and key in cache:
        return cache[key]
    dim = module.hpipm_ocp_qp_dim(N)
    _write_dims(module, dim, nx, nu, ng, N)
    objects = (module.hpipm_ocp_qp(dim), module.hpipm_ocp_qp_sol(dim),
               _new_solver(module, dim, cfg, warm))
    if cache is not None:
        if len(cache) >= 8:
            cache.clear()
        cache[key] = objects
    return objects


def solve_tracking(
    x_init: np.ndarray,
    reference: TrackingReference,
    plan: RegionPlan,
    corridor: NormalizedCorridor,
    path: Polyline,
    goal_position: np.ndarray,
    goal_progress: float,
    s0_bounds: Optional[Tuple[float, float]],
    nu0_bounds: Optional[Tuple[float, float]],
    warm_states: Optional[np.ndarray],
    warm_inputs: Optional[np.ndarray],
    cfg: ControllerConfig,
    remaining_ms: float,
    cache=None,
) -> SolveOutcome:
    """Solve one tracking QP. The controller handles native binding exceptions."""

    started = time.perf_counter()
    N = int(cfg.horizon)
    nx, nu = 8, 3
    x_init = np.asarray(x_init, dtype=float).reshape(-1)[:nx]
    module = hpipm_module()
    if plan is not None and not plan.ok:
        return SolveOutcome(False, plan.reason, plan.detail)
    directions, cos_facet = _facet_directions(cfg)
    m = directions.shape[0]
    width = _corridor_width(corridor, plan)
    ng = 4 * m + width
    A, B = _model(cfg)

    use_warm = bool(
        cfg.warm_start
        and warm_states is not None
        and warm_inputs is not None
        and warm_states.shape == (nx, N + 1)
        and warm_inputs.shape == (nu, N) and warm_start_supported()
    )
    qp, sol, solver = _workspace(module, nx, nu, ng, N, cfg, use_warm, cache)

    # ---- dynamics -------------------------------------------------------
    zeros8 = np.zeros(8)
    for k in range(N):
        qp.set("A", A, k)
        qp.set("B", B, k)
        qp.set("b", zeros8, k)

    # ---- costs ----------------------------------------------------------
    # All actuator terms and their cross block are constant across stages.
    E = np.eye(8)
    U = np.eye(3)
    base = np.zeros((8, 8))
    R = np.zeros((3, 3))
    S = np.zeros((3, 8))
    r = np.zeros(3)
    for axis in (0, 1):
        _add_term(base, zeros8, R, S, r, cfg.q_a,
                  (E[4 + axis] - E[2 + axis]) / cfg.tau, U[axis] / cfg.tau, 0.)
        R[axis, axis] += 2 * cfg.q_u / cfg.dt**2
    R[2, 2] = 2 * cfg.q_s
    for k in range(N):
        t, n, point = reference.t[k], reference.n[k], reference.r[k]
        rows = np.zeros((4, 8))
        rows[0, :2], rows[1, :2], rows[1, 6] = n, t, -1
        rows[2, 7], rows[3, 2:4], rows[3, 7] = 1, t, -1
        targets = np.array([n @ point, t @ point - reference.s[k], reference.nu_des[k], 0.])
        weighted = rows.T * (2 * np.array([cfg.q_c, cfg.q_l, cfg.q_nu, cfg.q_t]))
        qp.set("Q", base + weighted @ rows, k)
        qp.set("q", -weighted @ targets, k)
        qp.set("R", R, k)
        qp.set("S", S, k)
        qp.set("r", r, k)

    # terminal stage
    Q = np.zeros((8, 8))
    q = np.zeros(8)
    k = N
    n_k = reference.n[k]
    t_k = reference.t[k]
    r_k = reference.r[k]
    s_bar = reference.s[k]
    Ex = np.zeros(8)
    Ex[0:2] = n_k
    _add_term(Q, q, None, None, None, cfg.q_f * cfg.q_c, Ex, None, float(n_k @ r_k))
    Ex = np.zeros(8)
    Ex[0:2] = t_k
    Ex[6] = -1.0
    _add_term(Q, q, None, None, None, cfg.q_f * cfg.q_l, Ex, None, float(t_k @ r_k) - s_bar)
    Ex = np.zeros(8)
    Ex[7] = 1.0
    _add_term(Q, q, None, None, None, cfg.q_f * cfg.q_nu, Ex, None, float(reference.nu_des[k]))
    Ex = np.zeros(8)
    Ex[2:4] = t_k
    Ex[7] = -1.0
    _add_term(Q, q, None, None, None, cfg.q_f * cfg.q_t, Ex, None, 0.0)
    if path.length - float(reference.s[k]) < cfg.terminal_window_m:
        for axis in (0, 1):
            Ex = np.zeros(8)
            Ex[axis] = 1.0
            _add_term(Q, q, None, None, None, cfg.q_g, Ex, None, float(goal_position[axis]))
        Ex = np.zeros(8)
        Ex[6] = -1.0
        _add_term(Q, q, None, None, None, cfg.q_gs, Ex, None, -float(goal_progress))
        for axis in (0, 1):
            Ex = np.zeros(8)
            Ex[2 + axis] = 1.0
            _add_term(Q, q, None, None, None, cfg.q_gv, Ex, None, 0.0)
            Ex = np.zeros(8)
            Ex[4 + axis] = 1.0
            _add_term(Q, q, None, None, None, cfg.q_gc, Ex, None, 0.0)
        Ex = np.zeros(8)
        Ex[7] = 1.0
        _add_term(Q, q, None, None, None, cfg.q_gnu, Ex, None, 0.0)
    qp.set("Q", Q, N)
    qp.set("q", q, N)


    # ---- constraints ----------------------------------------------------
    Jbx = np.eye(8)
    Jbu = np.eye(3)
    for k in range(N + 1):
        C = np.zeros((ng, 3))
        Dn = np.zeros((ng, 8))
        lg = np.full(ng, -_BIG)
        ug = np.full(ng, _BIG)
        row = 0
        if k < N:
            row = _fill_input_rows(C, Dn, ug, cfg, directions, cos_facet, k, N)
        if k >= 1:
            row = _fill_velocity_rows(Dn, ug, cfg, directions, cos_facet, row)
            row = _fill_corridor_rows(Dn, ug, corridor, plan.stage_regions[k], row)
        qp.set("C", Dn, k)
        if k < N:
            qp.set("D", C, k)
        qp.set("lg", lg, k)
        qp.set("ug", ug, k)
        qp.set("Jbx", Jbx, k)
        if k == 0:
            lbx = x_init.copy()
            ubx = x_init.copy()
        else:
            lbx = np.full(8, -_BIG)
            ubx = np.full(8, _BIG)
            s_bar = float(reference.s[k])
            lbx[6] = max(0.0, s_bar - cfg.progress_trust_region)
            ubx[6] = min(path.length, s_bar + cfg.progress_trust_region)
            if lbx[6] > ubx[6]:
                lbx[6] = ubx[6] = min(max(s_bar, 0.0), path.length)
            lbx[7] = 0.0
            ubx[7] = cfg.nu_max
        qp.set("lbx", lbx, k)
        qp.set("ubx", ubx, k)
        if k < N:
            lbu = np.full(3, -_BIG)
            ubu = np.full(3, _BIG)
            lbu[2] = -cfg.a_s_max
            ubu[2] = cfg.a_s_max
            qp.set("Jbu", Jbu, k)
            qp.set("lbu", lbu, k)
            qp.set("ubu", ubu, k)

    if _elapsed_ms(started) > remaining_ms:
        return SolveOutcome(ok=False, reason=Reason.TIMEOUT, detail="budget exhausted before solve", elapsed_ms=_elapsed_ms(started))
    if use_warm:
        for k in range(N + 1):
            sol.set("x", np.ascontiguousarray(warm_states[:, k]), k)
        for k in range(N):
            sol.set("u", np.ascontiguousarray(warm_inputs[:, k]), k)
    solver.solve(qp, sol)
    status = int(solver.get("status"))
    iterations = int(solver.get("iter"))
    if _elapsed_ms(started) > remaining_ms:
        return SolveOutcome(False, Reason.TIMEOUT, status=status, elapsed_ms=_elapsed_ms(started))
    if status != 0:
        return SolveOutcome(
            ok=False,
            reason=Reason.QP_FAILED,
            detail=f"qp status {status}",
            status=status,
            iterations=iterations,
            elapsed_ms=_elapsed_ms(started),
        )
    states, inputs = _read_solution(sol, nx, nu, N)
    if not np.all(np.isfinite(states)) or not np.all(np.isfinite(inputs)):
        return SolveOutcome(
            ok=False,
            reason=Reason.QP_FAILED,
            detail="non-finite solution",
            status=status,
            iterations=iterations,
            elapsed_ms=_elapsed_ms(started),
        )

    outcome = _verify_tracking(
        states, inputs, x_init, reference, plan, corridor, path, cfg, A, B
    )
    outcome.status = status
    outcome.iterations = iterations
    outcome.elapsed_ms = _elapsed_ms(started)
    if outcome.elapsed_ms > remaining_ms:
        return SolveOutcome(False, Reason.TIMEOUT, elapsed_ms=outcome.elapsed_ms)
    outcome.warm_started = use_warm
    return outcome


def _verify_tracking(
    states: np.ndarray,
    inputs: np.ndarray,
    x_init: np.ndarray,
    reference: TrackingReference,
    plan: RegionPlan,
    corridor: NormalizedCorridor,
    path: Polyline,
    cfg: ControllerConfig,
    A: np.ndarray,
    B: np.ndarray,
) -> SolveOutcome:
    N = int(cfg.horizon)
    tol = float(cfg.residual_tol)
    directions, cos_facet = _facet_directions(cfg)
    worst: List[Tuple[float, str]] = []
    dynamics = float(np.max(np.abs(states[:, 0] - x_init)))
    for k in range(N):
        residual = states[:, k + 1] - (A @ states[:, k] + B @ inputs[:, k])
        dynamics = max(dynamics, float(np.max(np.abs(residual))))
    worst.append((dynamics - tol, "dynamics"))

    for k in range(N):
        c_next = states[4:6, k + 1]
        v_k = states[2:4, k]
        dc_k = inputs[0:2, k]
        worst.append((float(np.linalg.norm(c_next)) - cfg.c_max - tol, f"|c| stage {k + 1}"))
        worst.append((float(np.max(directions @ c_next)) - cfg.c_max * cos_facet - tol, f"c polygon stage {k + 1}"))
        worst.append((float(np.linalg.norm(dc_k)) - cfg.dt * cfg.r_max - tol, f"|dc| stage {k}"))
        worst.append((float(np.max(directions @ dc_k)) - cfg.dt * cfg.r_max * cos_facet - tol, f"dc polygon stage {k}"))
        worst.append((float(np.linalg.norm(c_next - v_k)) - cfg.tau * cfg.a_max - tol, f"|c-v| stage {k + 1}"))
        worst.append((float(np.max(directions @ (c_next - v_k))) - cfg.tau * cfg.a_max * cos_facet - tol, f"accel polygon stage {k + 1}"))
        worst.append((abs(float(inputs[2, k])) - cfg.a_s_max - tol, f"|eta| stage {k}"))

    for k in range(1, N + 1):
        v_k = states[2:4, k]
        worst.append((float(np.linalg.norm(v_k)) - cfg.v_max - tol, f"|v| stage {k}"))
        worst.append((float(np.max(directions @ v_k)) - cfg.v_max * cos_facet - tol, f"v polygon stage {k}"))
        s_k = float(states[6, k])
        worst.append((max(s_k - path.length, -s_k) - tol, f"s bounds stage {k}"))
        worst.append((abs(s_k - float(reference.s[k])) - cfg.progress_trust_region - tol, f"trust region stage {k}"))
        nu_k = float(states[7, k])
        worst.append((max(nu_k - cfg.nu_max, -nu_k) - tol, f"nu bounds stage {k}"))

    position = states[0:2, 0]
    worst.append((float(np.linalg.norm(position - x_init[0:2])) - tol, "stage 0 position pin"))
    worst.append((float(np.linalg.norm(states[2:4, 0] - x_init[2:4])) - tol, "stage 0 velocity pin"))
    worst.append((float(np.linalg.norm(states[4:6, 0] - x_init[4:6])) - tol, "stage 0 command pin"))
    s0 = float(states[6, 0])
    worst.append((max(s0 - path.length, -s0) - tol, "s bounds stage 0"))

    margin = float("inf")
    for k in range(N + 1):
        p_k = states[0:2, k]
        for region_id in plan.stage_regions[k]:
            region = corridor.regions[region_id]
            slack = float(np.max(region.A @ p_k - region.bias))
            margin = min(margin, -slack)
            if k >= 1:
                worst.append((slack - tol, f"corridor stage {k} region {region_id}"))

    for k in range(N):
        region_id = plan.interval_regions[k]
        region = corridor.regions[region_id]
        excursion = interval_violation(
            region,
            states[0:2, k],
            states[2:4, k],
            states[4:6, k + 1],
            cfg.dt,
            cfg.tau,
        )
        margin = min(margin, -excursion)
        worst.append((excursion - tol, f"interval check {k} region {region_id}"))

    distortion, jump = _linearisation_check(states, reference, path, cfg)

    violation = max(worst, key=lambda item: item[0])
    reason = Reason.HARD_VIOLATION if violation[0] > 0.0 else Reason.OK
    detail = "" if violation[0] <= 0.0 else f"worst residual {violation[0]:.3e} at {violation[1]}"
    return SolveOutcome(
        ok=violation[0] <= 0.0,
        reason=reason,
        detail=detail,
        states=states,
        inputs=inputs,
        max_dynamics_residual=dynamics,
        max_hard_residual=float(max(violation[0] + tol, 0.0)),
        min_corridor_margin=margin,
        linearization_distortion=distortion,
        branch_jump=jump,
        nominal_s=np.array(reference.s, copy=True),
    )


def _linearisation_check(
    states: np.ndarray,
    reference: TrackingReference,
    path: Polyline,
    cfg: ControllerConfig,
) -> Tuple[float, bool]:
    """Distortion of ``r(s) ~ r_k + t_k (s - s_k)`` and branch jumps."""

    N = int(cfg.horizon)
    if path.straight:
        return 0., False
    distortion = 0.0
    jump = False
    window = cfg.progress_trust_region + 0.5
    for k in range(N + 1):
        s_k = float(states[6, k])
        true_point, _, _ = path.pose(s_k)
        linear_point = reference.r[k] + reference.t[k] * (s_k - float(reference.s[k]))
        distortion = max(distortion, float(np.linalg.norm(true_point - linear_point)))
        if k >= 1:
            projection = path.project(
                states[0:2, k],
                hint=float(reference.s[k]),
                ahead=window,
                back=window,
                tie_m=cfg.projection_tie_m,
                branch_gap_m=cfg.projection_branch_gap_m,
            )
            if projection.ambiguous:
                jump = True
                continue
            global_s, global_d = path.nearest_global(states[0:2, k])
            if (
                abs(global_s - float(reference.s[k])) > window
                and global_d < projection.distance - 1e-6
            ):
                jump = True
    return distortion, jump


# ---------------------------------------------------------------------------
# hold QP (section 7.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JoinTarget:
    position: np.ndarray
    tangent: np.ndarray
    speed: float

    def bounds(self, cfg):
        # The forward component is a decision variable, bounded by the profile.
        t = self.tangent
        return (np.array([t, [-t[1], t[0]]]),
                np.array([0., -cfg.transition_lateral_tol]),
                np.array([self.speed, cfg.transition_lateral_tol]))


def _transition_cost(qp, k, N, cfg, join):
    E = np.eye(6)
    if k == N:
        Q = np.zeros((6, 6))
        q = np.zeros(6)
        for axis in (0, 1):
            _add_term(Q, q, None, None, None, cfg.q_g, E[axis], None, join.position[axis])
            _add_term(Q, q, None, None, None, cfg.q_gv, E[2+axis], None,
                      join.tangent[axis] * join.speed)
            _add_term(Q, q, None, None, None, cfg.q_gc, E[4+axis]-E[2+axis], None, 0.)
    else:
        # Penalize acceleration and command slew without pulling towards the
        # new path before reaching the overlap.
        diff = E[4:6] - E[2:4]
        w = 2 * cfg.q_a / cfg.tau**2
        Q = w * diff.T @ diff
        q = np.zeros(6)
        qp.set("S", w * diff, k)
        qp.set("R", (w + 2 * cfg.q_u / cfg.dt**2) * np.eye(2), k)
        qp.set("r", np.zeros(2), k)
    qp.set("Q", Q, k)
    qp.set("q", q, k)


def solve_hold(
    x_init: np.ndarray,
    plan: Optional[RegionPlan],
    corridor: Optional[NormalizedCorridor],
    warm_states: Optional[np.ndarray],
    warm_inputs: Optional[np.ndarray],
    anchor: Optional[np.ndarray],
    command_target: Optional[np.ndarray],
    command_box: Optional[Tuple[np.ndarray, np.ndarray]],
    cfg: ControllerConfig,
    remaining_ms: float,
    verify_geometry: bool,
    join: Optional[JoinTarget] = None,
    cache=None,
) -> SolveOutcome:
    """Horizontal QP shared by braking, hover and finite-horizon handovers."""

    started = time.perf_counter()
    N = len(plan.interval_regions) if join is not None else int(cfg.horizon)
    nx, nu = 6, 2
    x_init = np.asarray(x_init, dtype=float).reshape(-1)[:nx]
    if verify_geometry and (plan is None or corridor is None):
        return SolveOutcome(False, Reason.INVALID_PLAN, "missing hold corridor")
    module = hpipm_module()
    if plan is not None and not plan.ok:
        return SolveOutcome(False, plan.reason, plan.detail)
    directions, cos_facet = _facet_directions(cfg)
    m = directions.shape[0]
    width = 1
    if verify_geometry:
        width = 1
        for ids in plan.stage_regions[1:]:
            width = max(width, sum(corridor.regions[i].size for i in ids))
    ng = 4 * m + width + (2 if join is not None else 0)
    A, B = _model6(cfg)

    use_warm = bool(
        cfg.warm_start
        and warm_states is not None
        and warm_inputs is not None
        and warm_states.shape == (nx, N + 1)
        and warm_inputs.shape == (nu, N) and warm_start_supported()
    )
    qp, sol, solver = _workspace(module, nx, nu, ng, N, cfg, use_warm, cache)

    zeros6 = np.zeros(6)
    for k in range(N):
        qp.set("A", A, k)
        qp.set("B", B, k)
        qp.set("b", zeros6, k)

    hold_weight = cfg.w_terminal_scale
    for k in range(N + 1):
        if join is not None:
            _transition_cost(qp, k, N, cfg, join)
            continue
        Q = np.zeros((6, 6))
        q = np.zeros(6)
        R = np.zeros((2, 2))
        S = np.zeros((2, 6))
        r = np.zeros(2)
        if k < N:
            for axis in (0, 1):
                Ex = np.zeros(6)
                Ex[2 + axis] = 1.0
                _add_term(Q, q, R, S, r, cfg.w_v, Ex, None, 0.0)
                Ex = np.zeros(6)
                Ex[4 + axis] = 1.0
                _add_term(Q, q, R, S, r, cfg.w_c, Ex, np.eye(2)[axis], 0.0)
                Eu = np.zeros(2)
                Eu[axis] = 1.0 / cfg.dt
                _add_term(Q, q, R, S, r, cfg.w_d, np.zeros(6), Eu, 0.0)
            if anchor is not None:
                for axis in (0, 1):
                    Ex = np.zeros(6)
                    Ex[axis] = 1.0
                    _add_term(Q, q, R, S, r, cfg.w_hold_p, Ex, None, float(anchor[axis]))
            if command_target is not None:
                for axis in (0, 1):
                    Ex = np.zeros(6)
                    Ex[4 + axis] = 1.0
                    _add_term(Q, q, R, S, r, cfg.w_hold_c, Ex, np.eye(2)[axis], float(command_target[axis]))
            qp.set("R", R, k)
            qp.set("S", S, k)
            qp.set("r", r, k)
        else:
            for axis in (0, 1):
                Ex = np.zeros(6)
                Ex[2 + axis] = 1.0
                _add_term(Q, q, None, None, None, cfg.w_v * hold_weight, Ex, None, 0.0)
                Ex = np.zeros(6)
                Ex[4 + axis] = 1.0
                _add_term(Q, q, None, None, None, cfg.w_c * hold_weight, Ex, None, 0.0)
            if anchor is not None:
                for axis in (0, 1):
                    Ex = np.zeros(6)
                    Ex[axis] = 1.0
                    _add_term(Q, q, None, None, None, cfg.w_hold_p, Ex, None, float(anchor[axis]))
        qp.set("Q", Q, k)
        qp.set("q", q, k)



    Jbx = np.eye(6)
    Jbu = np.eye(2)
    for k in range(N + 1):
        C = np.zeros((ng, 2))
        Dn = np.zeros((ng, 6))
        lg = np.full(ng, -_BIG)
        ug = np.full(ng, _BIG)
        row = 0
        if k < N:
            row = _fill_input_rows(C, Dn, ug, cfg, directions, cos_facet, k, N)
        if k >= 1:
            row = _fill_velocity_rows(Dn, ug, cfg, directions, cos_facet, row)
            if verify_geometry:
                row = _fill_corridor_rows(Dn, ug, corridor, plan.stage_regions[k], row)
        if join is not None and k == N:
            rotation, lo, hi = join.bounds(cfg)
            Dn[-2:, 2:4] = rotation
            lg[-2:], ug[-2:] = lo, hi
        qp.set("C", Dn, k)
        if k < N:
            qp.set("D", C, k)
        qp.set("lg", lg, k)
        qp.set("ug", ug, k)
        qp.set("Jbx", Jbx, k)
        if k == 0:
            lbx = x_init.copy()
            ubx = x_init.copy()
        else:
            lbx = np.full(6, -_BIG)
            ubx = np.full(6, _BIG)
        if join is not None and k == N:
            lbx[:2] = join.position - cfg.transition_position_tol
            ubx[:2] = join.position + cfg.transition_position_tol
        qp.set("lbx", lbx, k)
        qp.set("ubx", ubx, k)
        if command_box is not None and k >= 1:
            lo, hi = command_box
            lbx[4:6] = np.maximum(lbx[4:6], np.asarray(lo, dtype=float))
            ubx[4:6] = np.minimum(ubx[4:6], np.asarray(hi, dtype=float))
            qp.set("lbx", lbx, k)
            qp.set("ubx", ubx, k)
        if k < N:
            lbu = np.full(2, -_BIG)
            ubu = np.full(2, _BIG)
            qp.set("Jbu", Jbu, k)
            qp.set("lbu", lbu, k)
            qp.set("ubu", ubu, k)

    if _elapsed_ms(started) > remaining_ms:
        return SolveOutcome(ok=False, reason=Reason.TIMEOUT, detail="budget exhausted before hold solve", elapsed_ms=_elapsed_ms(started))
    if use_warm:
        for k in range(N + 1):
            sol.set("x", np.ascontiguousarray(warm_states[:, k]), k)
        for k in range(N):
            sol.set("u", np.ascontiguousarray(warm_inputs[:, k]), k)
    solver.solve(qp, sol)
    status = int(solver.get("status"))
    iterations = int(solver.get("iter"))
    if _elapsed_ms(started) > remaining_ms:
        return SolveOutcome(False, Reason.TIMEOUT, status=status, elapsed_ms=_elapsed_ms(started))
    if status != 0:
        return SolveOutcome(
            ok=False,
            reason=Reason.QP_FAILED,
            detail=f"qp status {status}",
            status=status,
            iterations=iterations,
            elapsed_ms=_elapsed_ms(started),
        )
    states, inputs = _read_solution(sol, nx, nu, N)
    if not np.all(np.isfinite(states)) or not np.all(np.isfinite(inputs)):
        return SolveOutcome(
            ok=False,
            reason=Reason.QP_FAILED,
            detail="non-finite hold solution",
            status=status,
            iterations=iterations,
            elapsed_ms=_elapsed_ms(started),
        )

    outcome = _verify_hold(
        states,
        inputs,
        x_init,
        plan,
        corridor,
        cfg,
        A,
        B,
        verify_geometry,
    )
    if join is not None and outcome.ok:
        rotation, lo, hi = join.bounds(cfg)
        speed = rotation @ states[2:4, -1]
        residual = max(float(np.max(np.abs(states[:2, -1] - join.position))) - cfg.transition_position_tol,
                       float(np.max(lo - speed)), float(np.max(speed - hi)))
        outcome.max_hard_residual = max(outcome.max_hard_residual, residual)
        if residual > cfg.residual_tol:
            return SolveOutcome(False, Reason.HARD_VIOLATION, "terminal join residual")
    outcome.status = status
    outcome.iterations = iterations
    outcome.elapsed_ms = _elapsed_ms(started)
    if outcome.elapsed_ms > remaining_ms:
        return SolveOutcome(False, Reason.TIMEOUT, elapsed_ms=outcome.elapsed_ms)
    outcome.warm_started = use_warm
    return outcome


def _verify_hold(
    states: np.ndarray,
    inputs: np.ndarray,
    x_init: np.ndarray,
    plan: Optional[RegionPlan],
    corridor: Optional[NormalizedCorridor],
    cfg: ControllerConfig,
    A: np.ndarray,
    B: np.ndarray,
    verify_geometry: bool,
) -> SolveOutcome:
    N = inputs.shape[1]
    tol = float(cfg.residual_tol)
    directions, cos_facet = _facet_directions(cfg)
    worst: List[Tuple[float, str]] = []
    dynamics = float(np.max(np.abs(states[:, 0] - x_init)))
    for k in range(N):
        residual = states[:, k + 1] - (A @ states[:, k] + B @ inputs[:, k])
        dynamics = max(dynamics, float(np.max(np.abs(residual))))
    worst.append((dynamics - tol, "dynamics"))
    for k in range(N):
        c_next = states[4:6, k + 1]
        v_k = states[2:4, k]
        dc_k = inputs[0:2, k]
        worst.append((float(np.linalg.norm(c_next)) - cfg.c_max - tol, f"|c| stage {k + 1}"))
        worst.append((float(np.max(directions @ c_next)) - cfg.c_max * cos_facet - tol, f"c polygon stage {k + 1}"))
        worst.append((float(np.linalg.norm(dc_k)) - cfg.dt * cfg.r_max - tol, f"|dc| stage {k}"))
        worst.append((float(np.max(directions @ dc_k)) - cfg.dt * cfg.r_max * cos_facet - tol, f"dc polygon stage {k}"))
        worst.append((float(np.linalg.norm(c_next - v_k)) - cfg.tau * cfg.a_max - tol, f"|c-v| stage {k + 1}"))
        worst.append((float(np.max(directions @ (c_next - v_k))) - cfg.tau * cfg.a_max * cos_facet - tol, f"accel polygon stage {k + 1}"))
    for k in range(1, N + 1):
        v_k = states[2:4, k]
        worst.append((float(np.linalg.norm(v_k)) - cfg.v_max - tol, f"|v| stage {k}"))
        worst.append((float(np.max(directions @ v_k)) - cfg.v_max * cos_facet - tol, f"v polygon stage {k}"))
    x0 = np.asarray(x_init, dtype=float).reshape(-1)
    worst.append((float(np.linalg.norm(states[0:2, 0] - x0[0:2])) - tol, "stage 0 position pin"))

    margin = None
    if verify_geometry and corridor is not None and plan is not None and plan.ok:
        margin = float("inf")
        for k in range(1, N + 1):
            p_k = states[0:2, k]
            for region_id in plan.stage_regions[k]:
                region = corridor.regions[region_id]
                slack = float(np.max(region.A @ p_k - region.bias))
                margin = min(margin, -slack)
                worst.append((slack - tol, f"corridor stage {k} region {region_id}"))
        for k in range(N):
            region_id = plan.interval_regions[k]
            region = corridor.regions[region_id]
            excursion = interval_violation(
                region,
                states[0:2, k],
                states[2:4, k],
                states[4:6, k + 1],
                cfg.dt,
                cfg.tau,
            )
            margin = min(margin, -excursion)
            worst.append((excursion - tol, f"interval check {k} region {region_id}"))

    violation = max(worst, key=lambda item: item[0])
    reason = Reason.HARD_VIOLATION if violation[0] > 0.0 else Reason.OK
    detail = "" if violation[0] <= 0.0 else f"worst residual {violation[0]:.3e} at {violation[1]}"
    return SolveOutcome(
        ok=violation[0] <= 0.0,
        reason=reason,
        detail=detail,
        states=states,
        inputs=inputs,
        max_dynamics_residual=dynamics,
        max_hard_residual=float(max(violation[0] + tol, 0.0)),
        min_corridor_margin=margin,
    )
