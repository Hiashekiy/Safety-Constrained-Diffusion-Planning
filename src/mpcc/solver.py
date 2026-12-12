"""HPIPM assembly for the tracking and hold QPs (sections 4 and 7.1).

The module imports ``hpipm_python`` lazily so that the rest of the package
stays importable on machines without the native solver.  Every solve is
followed by an independent verification pass: dynamics residual, hard input
limits, corridor faces and the continuous time interval check.  A solution is
only reported as valid when all of them hold.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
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
_OSQP: Any = None
_COO: Any = None


def _load_qp_backend() -> Tuple[Any, Any]:
    """Import and cache the OSQP backend modules.

    ``scipy.sparse`` costs roughly 380 ms on first import, so the import is
    cached and warmed by :func:`prepare_backend` instead of running inside the
    first control step.
    """

    global _OSQP, _COO
    if _OSQP is None or _COO is None:
        import osqp as osqp_module  # type: ignore
        from scipy.sparse import coo_matrix as sparse_coo  # type: ignore

        _OSQP = osqp_module
        _COO = sparse_coo
    return _OSQP, _COO


def prepare_backend() -> None:
    """Warm the selected QP backend so the first control step stays in budget."""

    if solver_backend() == "osqp":
        _load_qp_backend()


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
    zero = np.zeros((2, 2))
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


def _dump_problem(
    data: Dict[Tuple[str, int], np.ndarray], nx: int, nu: int, N: int
) -> None:
    """Debug helper: pickle one assembled OCP for offline analysis."""

    import pickle
    from pathlib import Path

    directory = Path(__file__).resolve().parents[2] / "results" / "mpcc_dbg"
    directory.mkdir(parents=True, exist_ok=True)
    payload = {key: np.asarray(value) for key, value in data.items()}
    with (directory / f"qp_dump_nx{nx}.pkl").open("wb") as handle:
        pickle.dump({"data": payload, "nx": nx, "nu": nu, "N": N}, handle)


# ---------------------------------------------------------------------------
# tracking QP
# ---------------------------------------------------------------------------


def _corridor_width(corridor: NormalizedCorridor, plan: RegionPlan) -> int:
    width = 1
    for ids in plan.stage_regions[1:]:
        width = max(width, sum(corridor.regions[i].size for i in ids))
    return width


_BACKEND_ENV = "MPCC_SOLVER_BACKEND"


def solver_backend() -> str:
    """Return the requested QP backend, ``osqp`` (default) or ``hpipm``."""

    raw = os.environ.get(_BACKEND_ENV, "osqp").strip().lower()
    return raw if raw in ("osqp", "hpipm") else "osqp"


class _QpCollector:
    """Records the matrices a QP solver would receive, for the OSQP backend."""

    def __init__(self, nx: int, nu: int, N: int) -> None:
        self.nx = int(nx)
        self.nu = int(nu)
        self.N = int(N)
        self.data: Dict[Tuple[str, int], np.ndarray] = {}

    def set(self, field: str, value: Any, stage: int) -> None:
        self.data[(field, int(stage))] = np.array(value, dtype=float, copy=True)


def _solve_dense_qp(
    data: Dict[Tuple[str, int], np.ndarray],
    nx: int,
    nu: int,
    N: int,
    warm_states: Optional[np.ndarray],
    warm_inputs: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Solve one recorded OCP-structured QP with OSQP.

    The stacked variable is ``z = [x_0, u_0, x_1, u_1, ..., x_N]``.  The
    returned status follows the HPIPM convention, ``0`` when the problem was
    solved.
    """

    osqp, coo_matrix = _load_qp_backend()

    if os.environ.get("MPCC_QP_DUMP"):
        _dump_problem(data, nx, nu, N)

    offsets: List[int] = []
    pos = 0
    for k in range(N + 1):
        offsets.append(pos)
        pos += nx
        if k < N:
            pos += nu
    nz = pos

    p_rows: List[int] = []
    p_cols: List[int] = []
    p_vals: List[float] = []
    q = np.zeros(nz)

    def put(i: int, j: int, value: float) -> None:
        p_rows.append(i)
        p_cols.append(j)
        p_vals.append(float(value))

    def block(r0: int, c0: int, mat: Any) -> None:
        mat = np.asarray(mat, dtype=float)
        if mat.ndim == 1:
            for j, value in enumerate(mat):
                if value != 0.0:
                    put(r0, c0 + j, value)
            return
        rows, cols = mat.shape
        for i in range(rows):
            for j in range(cols):
                if mat[i, j] != 0.0:
                    put(r0 + i, c0 + j, mat[i, j])

    for k in range(N + 1):
        Q = data.get(("Q", k))
        if Q is not None:
            block(offsets[k], offsets[k], Q)
        qk = data.get(("q", k))
        if qk is not None:
            q[offsets[k] : offsets[k] + nx] += np.asarray(qk, dtype=float)
    for k in range(N):
        R = data.get(("R", k))
        if R is not None:
            block(offsets[k] + nx, offsets[k] + nx, R)
        S = data.get(("S", k))
        if S is not None:
            S = np.asarray(S, dtype=float)  # (nu, nx)
            block(offsets[k], offsets[k] + nx, S.T)
            block(offsets[k] + nx, offsets[k], S)
        rk = data.get(("r", k))
        if rk is not None:
            q[offsets[k] + nx : offsets[k] + nx + nu] += np.asarray(rk, dtype=float)

    a_rows: List[int] = []
    a_cols: List[int] = []
    a_vals: List[float] = []
    lower: List[float] = []
    upper: List[float] = []
    nrows = 0

    def put_row(row: int, col: int, value: float) -> None:
        a_rows.append(row)
        a_cols.append(col)
        a_vals.append(float(value))

    for k in range(N):
        A = data.get(("A", k))
        B = data.get(("B", k))
        b = data.get(("b", k))
        rhs = -np.asarray(b, dtype=float) if b is not None else np.zeros(nx)
        for i in range(nx):
            row = nrows + i
            if A is not None:
                for j in range(nx):
                    if A[i, j] != 0.0:
                        put_row(row, offsets[k] + j, A[i, j])
            if B is not None:
                for j in range(nu):
                    if B[i, j] != 0.0:
                        put_row(row, offsets[k] + nx + j, B[i, j])
            put_row(row, offsets[k + 1] + i, -1.0)
        lower.extend(rhs)
        upper.extend(rhs)
        nrows += nx

    for k in range(N + 1):
        lbx = data.get(("lbx", k))
        ubx = data.get(("ubx", k))
        if lbx is None or ubx is None:
            continue
        for i in range(nx):
            put_row(nrows + i, offsets[k] + i, 1.0)
        lower.extend(lbx)
        upper.extend(ubx)
        nrows += nx
    for k in range(N):
        lbu = data.get(("lbu", k))
        ubu = data.get(("ubu", k))
        if lbu is None or ubu is None:
            continue
        for i in range(nu):
            put_row(nrows + i, offsets[k] + nx + i, 1.0)
        lower.extend(lbu)
        upper.extend(ubu)
        nrows += nu

    for k in range(N + 1):
        C = data.get(("C", k))
        D = data.get(("D", k))
        ug = data.get(("ug", k))
        if ug is None:
            continue
        ug = np.asarray(ug, dtype=float)
        ng = ug.shape[0]
        for i in range(ng):
            row = nrows + i
            if k < N and C is not None:
                for j in range(nu):
                    if C[i, j] != 0.0:
                        put_row(row, offsets[k] + nx + j, C[i, j])
            if D is not None:
                for j in range(nx):
                    if D[i, j] != 0.0:
                        put_row(row, offsets[k] + j, D[i, j])
        lower.extend([-_BIG] * ng)
        upper.extend(ug)
        nrows += ng

    P = coo_matrix((p_vals, (p_rows, p_cols)), shape=(nz, nz)).tocsc()
    Amat = coo_matrix((a_vals, (a_rows, a_cols)), shape=(nrows, nz)).tocsc()
    lo = np.asarray(lower)
    hi = np.asarray(upper)
    lo = np.where(lo <= -0.5 * _BIG, -np.inf, lo)
    hi = np.where(hi >= 0.5 * _BIG, np.inf, hi)

    backend = osqp.OSQP()
    eps = float(os.environ.get("MPCC_QP_EPS", "1e-7"))
    polish = os.environ.get("MPCC_QP_POLISH", "0") == "1"
    backend.setup(
        P=P,
        q=q,
        A=Amat,
        l=lo,
        u=hi,
        eps_abs=eps,
        eps_rel=eps,
        max_iter=int(os.environ.get("MPCC_QP_MAX_ITER", "800")),
        verbose=False,
        warm_starting=True,
        polish=polish,
    )
    if warm_states is not None and warm_inputs is not None:
        try:
            xs = np.asarray(warm_states, dtype=float).reshape(nx, N + 1)
            us = np.asarray(warm_inputs, dtype=float).reshape(nu, N)
        except ValueError:
            xs = None
            us = None
        if xs is not None and us is not None:
            z0 = np.zeros(nz)
            for k in range(N + 1):
                z0[offsets[k] : offsets[k] + nx] = xs[:, k]
            for k in range(N):
                z0[offsets[k] + nx : offsets[k] + nx + nu] = us[:, k]
            backend.warm_start(x=z0)

    result = backend.solve()
    iterations = int(getattr(result.info, "iter", 0))
    info_status = str(result.info.status)
    if os.environ.get("MPCC_QP_DEBUG"):
        print(
            "osqp",
            info_status,
            "iter",
            iterations,
            "pri_res",
            getattr(result.info, "pri_res", None),
            "dua_res",
            getattr(result.info, "dua_res", None),
            "obj",
            getattr(result.info, "obj_val", None),
            "run",
            getattr(result.info, "run_time", None),
        )
    if info_status in ("solved", "solved inaccurate"):
        status = 0
    elif info_status in ("primal infeasible", "dual infeasible"):
        if os.environ.get("MPCC_QP_DEBUG") == "2":
            np.savez(
                os.path.join(os.environ.get("MPCC_QP_DUMP_DIR", "."), "qp_dump.npz"),
                P=P.toarray(),
                q=q,
                A=Amat.toarray(),
                l=lo,
                u=hi,
                offsets=np.asarray(offsets),
                nx=nx,
                nu=nu,
                N=N,
            )
            print("qp dumped: P", P.shape, "A", Amat.shape, "finite_l", int(np.isfinite(lo).sum()), "finite_u", int(np.isfinite(hi).sum()))
        status = 2
    else:
        status = 1
    states = np.zeros((nx, N + 1))
    inputs = np.zeros((nu, N))
    if status == 0 and result.x is not None:
        z = np.asarray(result.x, dtype=float)
        for k in range(N + 1):
            states[:, k] = z[offsets[k] : offsets[k] + nx]
        for k in range(N):
            inputs[:, k] = z[offsets[k] + nx : offsets[k] + nx + nu]
    return states, inputs, status, iterations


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
) -> SolveOutcome:
    """Solve one tracking QP and verify it.  Never raises for solver issues."""

    started = time.perf_counter()
    N = int(cfg.horizon)
    nx, nu = 8, 3
    x_init = np.asarray(x_init, dtype=float).reshape(-1)[:nx]
    backend = solver_backend()
    module = None
    if backend == "hpipm":
        try:
            module = hpipm_module()
        except SolverUnavailable as exc:
            return SolveOutcome(ok=False, reason=Reason.QP_FAILED, detail=str(exc), elapsed_ms=_elapsed_ms(started))
    if not plan.ok:
        return SolveOutcome(ok=False, reason=plan.reason, detail=plan.detail, elapsed_ms=_elapsed_ms(started))

    directions, cos_facet = _facet_directions(cfg)
    m = directions.shape[0]
    width = _corridor_width(corridor, plan)
    ng = 4 * m + width
    A, B = _model(cfg)

    dim = None
    if backend == "osqp":
        qp: Any = _QpCollector(nx, nu, N)
    else:
        dim = module.hpipm_ocp_qp_dim(N)
        _write_dims(module, dim, nx, nu, ng, N)
        qp = module.hpipm_ocp_qp(dim)
    use_warm = bool(
        cfg.warm_start
        and warm_states is not None
        and warm_inputs is not None
        and warm_states.shape == (nx, N + 1)
        and warm_inputs.shape == (nu, N)
    )

    # ---- dynamics -------------------------------------------------------
    zeros8 = np.zeros(8)
    zeros3 = np.zeros(3)
    for k in range(N):
        qp.set("A", A, k)
        qp.set("B", B, k)
        qp.set("b", zeros8, k)

    # ---- costs ----------------------------------------------------------
    for k in range(N):
        Q = np.zeros((8, 8))
        q = np.zeros(8)
        R = np.zeros((3, 3))
        S = np.zeros((3, 8))
        r = np.zeros(3)
        n_k = reference.n[k]
        t_k = reference.t[k]
        r_k = reference.r[k]
        s_bar = reference.s[k]
        Ex = np.zeros(8)
        Ex[0:2] = n_k
        _add_term(Q, q, R, S, r, cfg.q_c, Ex, None, float(n_k @ r_k))
        Ex = np.zeros(8)
        Ex[0:2] = t_k
        Ex[6] = -1.0
        _add_term(Q, q, R, S, r, cfg.q_l, Ex, None, float(t_k @ r_k) - s_bar)
        Ex = np.zeros(8)
        Ex[7] = 1.0
        _add_term(Q, q, R, S, r, cfg.q_nu, Ex, None, float(reference.nu_des[k]))
        Ex = np.zeros(8)
        Ex[2:4] = t_k
        Ex[7] = -1.0
        _add_term(Q, q, R, S, r, cfg.q_t, Ex, None, 0.0)
        for axis in (0, 1):
            Ex = np.zeros(8)
            Ex[2 + axis] = -1.0 / cfg.tau
            Ex[4 + axis] = 1.0 / cfg.tau
            Eu = np.zeros(3)
            Eu[axis] = 1.0 / cfg.tau
            _add_term(Q, q, R, S, r, cfg.q_a, Ex, Eu, 0.0)
        for axis in (0, 1):
            Eu = np.zeros(3)
            Eu[axis] = 1.0 / cfg.dt
            _add_term(Q, q, R, S, r, cfg.q_u, np.zeros(8), Eu, 0.0)
        Eu = np.zeros(3)
        Eu[2] = 1.0
        _add_term(Q, q, R, S, r, cfg.q_s, np.zeros(8), Eu, 0.0)
        qp.set("Q", Q, k)
        qp.set("q", q, k)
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
        Ex[4:6] = 1.0
        _add_term(Q, q, None, None, None, cfg.q_gc, Ex, None, 0.0)
        Ex = np.zeros(8)
        Ex[7] = 1.0
        _add_term(Q, q, None, None, None, cfg.q_gnu, Ex, None, 0.0)
    qp.set("Q", Q, N)
    qp.set("q", q, N)
    qp.set("b", zeros8, N)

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
        qp.set("C", C, k)
        qp.set("D", Dn, k)
        qp.set("lg", lg, k)
        qp.set("ug", ug, k)
        qp.set("Jbx", Jbx, k)
        if k == 0:
            lbx = x_init.copy()
            ubx = x_init.copy()
            if s0_bounds is None:
                s_obs = float(reference.s[0])
                window = cfg.progress_sync_window
                lbx[6] = max(0.0, s_obs - window)
                ubx[6] = min(path.length, s_obs + window)
            else:
                lbx[6] = max(0.0, min(float(s0_bounds[0]), path.length))
                ubx[6] = max(0.0, min(float(s0_bounds[1]), path.length))
            if lbx[6] > ubx[6]:
                lbx[6] = ubx[6] = 0.5 * (lbx[6] + ubx[6])
            if nu0_bounds is None:
                lbx[7] = 0.0
                ubx[7] = cfg.nu_max
            else:
                lbx[7] = max(0.0, min(float(nu0_bounds[0]), cfg.nu_max))
                ubx[7] = max(0.0, min(float(nu0_bounds[1]), cfg.nu_max))
            if lbx[7] > ubx[7]:
                lbx[7] = ubx[7] = 0.5 * (lbx[7] + ubx[7])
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
    if backend == "osqp":
        try:
            states, inputs, status, iterations = _solve_dense_qp(
                qp.data,
                nx,
                nu,
                N,
                warm_states if use_warm else None,
                warm_inputs if use_warm else None,
            )
        except Exception as exc:
            return SolveOutcome(ok=False, reason=Reason.QP_FAILED, detail=f"osqp raised: {exc}", elapsed_ms=_elapsed_ms(started))
    else:
        sol = module.hpipm_ocp_qp_sol(dim)
        solver = _new_solver(module, dim, cfg, use_warm)
        if use_warm:
            for k in range(N + 1):
                sol.set("x", np.ascontiguousarray(warm_states[:, k]), k)
            for k in range(N):
                sol.set("u", np.ascontiguousarray(warm_inputs[:, k]), k)
        try:
            solver.solve(qp, sol)
        except Exception as exc:
            return SolveOutcome(ok=False, reason=Reason.QP_FAILED, detail=f"solver raised: {exc}", elapsed_ms=_elapsed_ms(started))
        status = int(solver.get("status"))
        iterations = int(solver.get("iter"))
        states, inputs = _read_solution(sol, nx, nu, N)
    solve_ms = _elapsed_ms(started)
    if status != 0:
        return SolveOutcome(
            ok=False,
            reason=Reason.QP_FAILED,
            detail=f"qp status {status}",
            status=status,
            iterations=iterations,
            elapsed_ms=solve_ms,
        )
    if not np.all(np.isfinite(states)) or not np.all(np.isfinite(inputs)):
        return SolveOutcome(
            ok=False,
            reason=Reason.QP_FAILED,
            detail="non-finite solution",
            status=status,
            iterations=iterations,
            elapsed_ms=solve_ms,
        )

    outcome = _verify_tracking(
        states, inputs, x_init, reference, plan, corridor, path, cfg, A, B
    )
    outcome.status = status
    outcome.iterations = iterations
    outcome.elapsed_ms = _elapsed_ms(started)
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
    dynamics = 0.0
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
        max_hard_residual=float(max(violation[0], 0.0)),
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
) -> SolveOutcome:
    """Braking / hover QP on the horizontal 6 state model."""

    started = time.perf_counter()
    N = int(cfg.horizon)
    nx, nu = 6, 2
    x_init = np.asarray(x_init, dtype=float).reshape(-1)[:nx]
    backend = solver_backend()
    module = None
    if backend == "hpipm":
        try:
            module = hpipm_module()
        except SolverUnavailable as exc:
            return SolveOutcome(ok=False, reason=Reason.QP_FAILED, detail=str(exc), elapsed_ms=_elapsed_ms(started))
    if verify_geometry:
        if not plan.ok:
            return SolveOutcome(ok=False, reason=plan.reason, detail=plan.detail, elapsed_ms=_elapsed_ms(started))
        if corridor is None:
            return SolveOutcome(ok=False, reason=Reason.INVALID_PLAN, detail="missing corridor", elapsed_ms=_elapsed_ms(started))

    directions, cos_facet = _facet_directions(cfg)
    m = directions.shape[0]
    width = 1
    if verify_geometry:
        width = 1
        for ids in plan.stage_regions[1:]:
            width = max(width, sum(corridor.regions[i].size for i in ids))
    ng = 4 * m + width
    A, B = _model6(cfg)

    dim = None
    if backend == "osqp":
        qp: Any = _QpCollector(nx, nu, N)
    else:
        dim = module.hpipm_ocp_qp_dim(N)
        _write_dims(module, dim, nx, nu, ng, N)
        qp = module.hpipm_ocp_qp(dim)
    use_warm = bool(
        cfg.warm_start
        and warm_states is not None
        and warm_inputs is not None
        and warm_states.shape == (nx, N + 1)
        and warm_inputs.shape == (nu, N)
    )

    zeros6 = np.zeros(6)
    zeros2 = np.zeros(2)
    for k in range(N):
        qp.set("A", A, k)
        qp.set("B", B, k)
        qp.set("b", zeros6, k)

    hold_weight = cfg.w_terminal_scale
    for k in range(N + 1):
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
                _add_term(Q, q, R, S, r, cfg.w_c, Ex, None, 0.0)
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
                    _add_term(Q, q, R, S, r, cfg.w_hold_c, Ex, None, float(command_target[axis]))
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

    qp.set("b", zeros6, N)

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
        qp.set("C", C, k)
        qp.set("D", Dn, k)
        qp.set("lg", lg, k)
        qp.set("ug", ug, k)
        qp.set("Jbx", Jbx, k)
        if k == 0:
            lbx = x_init.copy()
            ubx = x_init.copy()
        else:
            lbx = np.full(6, -_BIG)
            ubx = np.full(6, _BIG)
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
    if backend == "osqp":
        try:
            states, inputs, status, iterations = _solve_dense_qp(
                qp.data,
                nx,
                nu,
                N,
                warm_states if use_warm else None,
                warm_inputs if use_warm else None,
            )
        except Exception as exc:
            return SolveOutcome(ok=False, reason=Reason.QP_FAILED, detail=f"osqp raised: {exc}", elapsed_ms=_elapsed_ms(started))
    else:
        sol = module.hpipm_ocp_qp_sol(dim)
        solver = _new_solver(module, dim, cfg, use_warm)
        if use_warm:
            for k in range(N + 1):
                sol.set("x", np.ascontiguousarray(warm_states[:, k]), k)
            for k in range(N):
                sol.set("u", np.ascontiguousarray(warm_inputs[:, k]), k)
        try:
            solver.solve(qp, sol)
        except Exception as exc:
            return SolveOutcome(ok=False, reason=Reason.QP_FAILED, detail=f"solver raised: {exc}", elapsed_ms=_elapsed_ms(started))
        status = int(solver.get("status"))
        iterations = int(solver.get("iter"))
        states, inputs = _read_solution(sol, nx, nu, N)
    if status != 0:
        return SolveOutcome(
            ok=False,
            reason=Reason.QP_FAILED,
            detail=f"qp status {status}",
            status=status,
            iterations=iterations,
            elapsed_ms=_elapsed_ms(started),
        )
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
    outcome.status = status
    outcome.iterations = iterations
    outcome.elapsed_ms = _elapsed_ms(started)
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
    N = int(cfg.horizon)
    tol = float(cfg.residual_tol)
    directions, cos_facet = _facet_directions(cfg)
    worst: List[Tuple[float, str]] = []
    dynamics = 0.0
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
        max_hard_residual=float(max(violation[0], 0.0)),
        min_corridor_margin=margin,
    )
