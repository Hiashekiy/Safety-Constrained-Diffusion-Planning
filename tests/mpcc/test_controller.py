import math

import numpy as np
import pytest

from mpcc import (Command, ControlRequest, ControllerConfig, Corridor, InvalidPlan,
                  MPCCController, Polyline, Reason, Region, VehicleState, normalise_corridor)
from mpcc import solver
from mpcc.path import NormalizedRegion, interval_violation, speed_profile

CFG = ControllerConfig(horizon=6, budget_ms=500)
STATE = VehicleState([0., 0., 2.], [0., 0., 0.], 0.)


def update(i=1, length=1., width=2.):
    region = Region([[2, 0], [-2, 0]], [2*width, 2*width])
    tube = Corridor([0, length], [region, region], .1)
    return ControlRequest(Command.UPDATE, [[0, 0], [length, 0]], tube, i)


def test_model():
    A, B = solver._model(CFG)
    x = np.array([0., 0., 1., 0., 1., 0., 0., .5])
    y = A @ x + B @ [.2, 0, 1]
    np.testing.assert_allclose(y, [.105403, 0, 1.097317, 0, 1.2, 0, .055, .6], atol=1e-6)
    p, v = 0., 1.
    for _ in range(10000):
        p += v * 1e-5
        v += (1.2-v) * 1e-5 / CFG.tau
    np.testing.assert_allclose([p, v], y[[0, 2]], atol=4e-6)
    np.testing.assert_allclose(B[[0, 2], 0], [CFG.e, CFG.b])
    with pytest.raises(ValueError):
        CFG.replace(tau=0)


def test_interval_peak():
    region = NormalizedRegion(np.array([[1., 0]]), np.array([.005]), 0)
    assert -.04 + .15*.6*CFG.b < .005
    peak = interval_violation(region, [0, 0], [.2, 0], [-.4, 0], .1, .15)
    assert peak == pytest.approx(.025 - .06*math.log(1.5))


@pytest.mark.parametrize("direction", [[1, 0], [0, 1], [-1, 0]])
def test_projection(direction):
    path = Polyline([[0, 0], [0, 0], [2, 0]])
    assert path.project([1, 0], 0, 2, 0, direction).s == 1
    assert speed_profile(path, CFG)[1][-1] == 0


def test_crossing():
    path = Polyline([[-1, -1], [1, 1], [-1, 1], [1, -1]])
    assert path.project([0, 0], path.length/2, 5, 5).ambiguous
    assert not path.project([0, 0], 1, 1, 1).ambiguous


def test_corridor():
    region = update().corridor.regions[0]
    tube = normalise_corridor(Corridor([0, 0, 1], [region]*3), 1, .001, .1)
    assert tube.station_regions == ((0, 1), (2,))
    assert tube.regions[0].clearance([1, 0]) == pytest.approx(.9)
    with pytest.raises(InvalidPlan):
        normalise_corridor(update().corridor, 4, .001, 0)
    with pytest.raises(InvalidPlan):
        normalise_corridor(Corridor([0, 1], [Region([[0, 0]], [1])]*2), 1, .001, 0)


class Fake:
    status = 0
    defect = 0.
    reads = 0

    def __init__(self):
        self.data = {}

    def set(self, field, value, k):
        self.data[field, k] = value

    def solve(self, qp, sol):
        pass

    def get(self, field, k=None):
        if field == "status":
            return self.status
        if field == "iter":
            return 1
        self.reads += 1
        assert self.status == 0
        if field == "x":
            return np.full(len(self.data["Q", k]), self.defect)
        return np.zeros(len(self.data["R", k]))


@pytest.fixture
def fake(monkeypatch):
    f = Fake()
    monkeypatch.setattr(solver, "hpipm_module", lambda: None)
    monkeypatch.setattr(solver, "_workspace", lambda *a: (f, f, f))
    return f


def test_objective(fake):
    assert MPCCController(CFG).step(STATE, update(length=.3)).success
    d = fake.data
    assert d["C", 0].shape[1] == 8 and d["D", 0].shape[1] == 3
    assert ("R", 6) not in d and ("D", 6) not in d and ("b", 6) not in d
    assert d["S", 0].shape == (3, 8)
    rng = np.random.default_rng(42)
    for k in (0, CFG.horizon):
        Q = d["Q", k]
        if k == 0:
            Q = np.block([[Q, d["S", k].T], [d["S", k], d["R", k]]])
        assert np.linalg.eigvalsh(Q).min() >= -1e-10
        for _ in range(10):
            y = rng.normal(size=len(Q))
            p, v, c, s, nu = y[:2], y[2:4], y[4:6], y[6], y[7]
            cost = 10*p[1]**2 + 4*(p[0]-s)**2 + 2*nu**2 + 3*(v[0]-nu)**2
            q = d["q", k]
            if k == 0:
                dc = y[8:10]
                cost += .08*np.sum(((c+dc-v)/.15)**2) + 4*(dc@dc) + .1*y[10]**2
                q = np.r_[q, d["r", k]]
            else:
                cost = 3*cost + 20*(p@p) + 8*(v@v) + 3*(c@c) + 4*s*s + 4*nu*nu
            assert .5*y@Q@y == pytest.approx(cost)
            assert np.isfinite(q).all()


@pytest.mark.parametrize("status,defect", [(2, 0), (0, np.nan), (0, .1)])
def test_bad_solution(fake, status, defect):
    fake.status, fake.defect = status, defect
    ctl = MPCCController(CFG)
    r = ctl.step(STATE, update())
    assert not r.success and r.command_valid and r.debug.fallback == "rollout"
    if status:
        assert fake.reads == 0
    fake.status = fake.defect = 0
    assert not ctl.step(STATE, update()).success
    assert ctl.step(STATE, update(2)).success


def test_atomic_and_hover(fake):
    ctl = MPCCController(CFG)
    r = ctl.step(STATE, update())
    r.velocity[:] = 8
    r.debug.predicted_states[:] = 8
    assert not ctl.last_debug.predicted_states.any()
    assert ctl.step(STATE, ControlRequest(Command.HOVER)).success
    assert ctl.step(STATE, update()).reason == Reason.HOLDING
    assert ctl.step(STATE, update(1, width=3)).reason == Reason.ID_CONFLICT
    assert ctl.step(STATE, update(0)).reason == Reason.STALE_UPDATE
    r = ctl.step(STATE, update(2, width=.8))
    assert r.reason == Reason.GOAL_OUTSIDE_CORRIDOR and r.debug.active_path_id == 1
    # An input-error rejection never invalidates the trajectory itself (section 3.1).
    assert ctl.step(STATE, update(2)).success
    assert ctl.step(STATE, ControlRequest()).success


def test_fail_closed(fake):
    fake.status = 1
    ctl = MPCCController(CFG, c_prev=[3, 3])
    r = ctl.step(STATE, update())
    assert not r.command_valid and r.velocity is None and r.yaw_rate is None
    r = ctl.step(VehicleState([0, 0, np.nan], [0]*3, 0), ControlRequest())
    assert r.reason == Reason.INVALID_STATE
    ctl = MPCCController(CFG.replace(budget_ms=.0001, brake_reserve_ms=0))
    r = ctl.step(STATE, update())
    assert r.reason == Reason.TIMEOUT and not r.command_valid


def test_hpipm():
    pytest.importorskip("hpipm_python")
    ctl = MPCCController(ControllerConfig(budget_ms=500))
    r = ctl.step(STATE, update())
    assert r.success and r.debug.solver_status == 0
    assert r.velocity[0] > 0 and r.velocity[2] == 0
    np.testing.assert_allclose(r.velocity[:2], r.debug.predicted_inputs[:2, 0], atol=1e-6)
    assert r.debug.geometry_verified

def test_brake_after_takeover_and_resume(fake):
    ctl = MPCCController(CFG)
    assert ctl.step(STATE, update()).success
    fake.status = 2
    r = ctl.step(STATE, update(2))
    assert not r.success and r.debug.active_path_id == 1
    assert r.debug.fallback == "rollout" and r.debug.geometry_verified
    fake.status = 0
    assert not ctl.step(STATE, update(2)).success
    # Braking owns CONTINUE until the stop is confirmed (section 4.1).
    r = ctl.step(STATE, ControlRequest())
    assert not r.success and r.reason == Reason.BRAKING and not r.debug.warm_start_enabled


def test_diagonal_violation():
    A, B = solver._model6(CFG)
    X = np.zeros((6, CFG.horizon + 1))
    U = np.zeros((2, CFG.horizon))
    U[:, 0] = .31
    for k in range(CFG.horizon):
        X[:, k+1] = A @ X[:, k] + B @ U[:, k]
    out = solver._verify_hold(X, U, X[:, 0], None, None, CFG, A, B, False)
    assert not out.ok and out.reason == Reason.HARD_VIOLATION


def test_no_path_anchor_and_yaw(fake):
    ctl = MPCCController(CFG)
    r = ctl.step(STATE, ControlRequest())
    assert not r.success and r.reason == Reason.NO_PATH and r.command_valid
    assert r.remaining_distance is None and not r.debug.geometry_verified
    m = VehicleState([0, 0, 1.], [0]*3, math.pi/2)
    r = ctl.step(m, ControlRequest(Command.HOVER))
    assert r.velocity[2] == .5 and r.yaw_rate == -1
    assert not r.finished


@pytest.mark.parametrize("end", [[5, 0], [0, 5], [-5, 0]])
def test_incompatible_handover(end):
    pytest.importorskip("hpipm_python")
    from scripts.validate_mpcc_offline import _corridor
    ctl = MPCCController(ControllerConfig(budget_ms=500), c_prev=[2., 0.])
    moving = VehicleState([0., 0., 2.], [2., 0., 0.], 0.)
    initial = [[0., 0.], [10., 0.]]
    assert ctl.step(moving, ControlRequest(Command.UPDATE, initial, _corridor(initial, 3.), 1)).success
    path = [[0., 0.], end]
    tube = _corridor(path, .15)
    r = ctl.step(moving, ControlRequest(Command.UPDATE, path, tube, 2))
    assert not r.success and r.command_valid
    assert r.debug.geometry_verified and r.debug.active_path_id == 1
    assert r.debug.fallback == "brake"


def test_nominal_witness_never_expands_hard_faces():
    from mpcc import plan_regions
    region = Region([[0, 1]], [.1])
    tube = normalise_corridor(Corridor([0, 1], [region]*2, .1), 1, .001, .1)
    nominal = np.column_stack((np.linspace(0, 1, 7), np.full(7, .04)))
    cfg = CFG.replace(region_overlap_m=.02)
    assert plan_regions(tube, [0, -.1], nominal, nominal[:, 0], cfg, True).ok
    rejected = plan_regions(tube, [0, .04], nominal, nominal[:, 0], cfg, True)
    assert not rejected.ok and rejected.reason == Reason.OUTSIDE_NEW_CORRIDOR
    assert tube.regions[0].clearance([0, .04]) == pytest.approx(-.04)
