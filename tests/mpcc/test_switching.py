"""Acceptance tests A-H of the trajectory switching redesign (spec section 10)."""
import numpy as np
import pytest

pytest.importorskip("hpipm_python")

from scripts.validate_mpcc_offline import VelocityLoopSim, _arc_points, _corridor, _straight
from mpcc import (Command, ControlRequest, ControllerConfig, Corridor, MPCCController,
                  Reason, Region)
from mpcc import solver
from mpcc import controller as controller_module
from mpcc.solver import SolveOutcome

CFG = ControllerConfig(budget_ms=500)


class Rig:
    """One controller driven by the same first order velocity loop the panel uses."""

    def __init__(self, position=(0., 0.), velocity=(0., 0.)):
        self.ctl = MPCCController(CFG, c_prev=np.asarray(velocity, dtype=float))
        self.sim = VelocityLoopSim(position, velocity)
        self.before = (self.sim.position.copy(), self.sim.velocity.copy())

    def step(self, request=None):
        self.before = (self.sim.position.copy(), self.sim.velocity.copy())
        result = self.ctl.step(self.sim.state(), request or ControlRequest())
        if result.command_valid:
            self.sim.advance(result.velocity[:2], CFG.dt)
            self.sim.yaw += CFG.dt * result.yaw_rate
        return result

    def update(self, points, half_width=1.5, identifier=1, margin=.1):
        return ControlRequest(Command.UPDATE, points, _corridor(points, half_width, margin),
                              identifier)


def committed(**kwargs):
    """A rig moving at 2 m/s along a 12 m straight with a wide old corridor."""
    rig = Rig((0., 0.), (2., 0.))
    assert rig.step(rig.update(_straight(12.), 3., 1)).success
    return rig


TURN = _arc_points([(2.0, 0.0), (2.0, 6.0)])
FAR = _arc_points([(20.0, 0.0), (20.0, 8.0)])


def test_a_direct_attach_from_rest():
    rig = Rig()
    r = rig.step(rig.update(_straight(8.)))
    assert r.success and r.mode == "TRACKING"
    assert r.debug.active_path_id == 1 and r.debug.pending_path_id is None
    assert r.debug.direct_reject_reason is None and r.debug.stopped_cycles == 0


def test_a_direct_handover_while_moving():
    rig = committed()
    rig.step()
    assert rig.before[1][0] > 1.9
    r = rig.step(rig.update(_straight(12.), .55, 2))
    assert r.success and r.mode == "TRACKING"
    assert r.debug.active_path_id == 2 and r.debug.fallback == "none"


def test_b_brakes_along_the_old_path():
    rig = committed()
    r = rig.step(rig.update(TURN, .55, 2))
    assert not r.success and r.mode == "BRAKING"
    assert r.debug.active_path_id == 1 and r.debug.pending_path_id == 2
    assert r.debug.corridor_path_id == 1 and r.debug.fallback == "brake"
    assert r.debug.direct_reject_reason in (Reason.OUTSIDE_NEW_CORRIDOR,
                                            Reason.NO_CORRIDOR_CHAIN)
    cycles = [r] + [rig.step() for _ in range(8)]
    commands = [float(np.linalg.norm(x.velocity[:2])) for x in cycles]
    measured = [x.debug.measured_speed for x in cycles]
    assert commands[0] > 1.0, "the brake command is never zeroed in one cycle"
    assert all(b <= a + 1e-9 for a, b in zip(commands, commands[1:]))
    assert all(b <= a + 1e-6 for a, b in zip(measured, measured[1:]))
    assert all(x.debug.geometry_verified for x in cycles)
    assert all(x.debug.active_path_id == 1 for x in cycles)
    assert all(x.debug.pending_path_id == 2 for x in cycles)
    assert all(x.replan_request is None for x in cycles)


def test_c_attach_from_rest_after_the_stop():
    rig = committed()
    assert rig.step(rig.update(TURN, .55, 2)).mode == "BRAKING"
    seen = 0
    for _ in range(60):
        r = rig.step()
        seen = max(seen, r.debug.stopped_cycles)
        if r.success and r.debug.active_path_id == 2:
            break
    else:
        pytest.fail("the stopped retry never accepted the new trajectory")
    stop, speed = rig.before
    assert r.mode == "TRACKING" and r.debug.pending_path_id is None
    assert r.debug.retried_from_stop
    assert seen >= CFG.stop_confirm_cycles - 1, "the stop was confirmed before the retry"
    assert float(np.linalg.norm(speed)) <= CFG.stop_speed_threshold
    assert 1.4 < stop[0] < 2.6, "the retry starts from the measured stop position"
    assert float(np.linalg.norm(r.velocity[:2])) <= .5, "attach starts from rest"
    assert r.replan_request is None


def stopped(rig, request):
    """Drives the rig from the direct rejection to the replan request."""
    assert rig.step(request).mode == "BRAKING"
    for _ in range(60):
        r = rig.step()
        if r.replan_request is not None:
            return r, rig.before[0].copy()
    pytest.fail("no replan request after the stop")


def test_d_stopped_outside_requests_one_replan():
    rig = committed()
    r, stop = stopped(rig, rig.update(FAR, .5, 2))
    req = r.replan_request
    assert r.mode == "REPLANNING" and r.debug.hold_reason == "WAIT_REPLAN"
    assert req.required and req.rejected_trajectory_id == 2
    assert req.reason == Reason.OUTSIDE_NEW_CORRIDOR
    np.testing.assert_allclose(req.current_position[:2], stop, atol=1e-6)
    assert float(np.linalg.norm(req.current_velocity[:2])) <= CFG.stop_speed_threshold
    for _ in range(6):
        later = rig.step()
        assert later.replan_request is None and later.mode == "REPLANNING"
    assert float(np.linalg.norm(rig.sim.position - stop)) < .02


def test_e_stopped_without_a_corridor_chain():
    rig = committed()
    box = lambda x0, x1, y0, y1: Region([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]],
                                        [x1, -x0, y1, -y0])
    split = Corridor([0., 6.], [box(-.5, 3., -1., 1.), box(-.5, 3., 5., 7.)])
    r, stop = stopped(rig, ControlRequest(Command.UPDATE, TURN, split, 2))
    assert r.replan_request.reason == Reason.NO_CORRIDOR_CHAIN
    assert r.replan_request.rejected_trajectory_id == 2
    np.testing.assert_allclose(r.replan_request.current_position[:2], stop, atol=1e-6)
    assert 1.4 < stop[0] < 3.0, "the stop point is inside the first region"


def resume_points(origin):
    return _straight(6.) + np.asarray(origin, dtype=float)


def test_f_waiting_for_replan_then_attach():
    rig = committed()
    r, stop = stopped(rig, rig.update(FAR, .5, 2))
    for _ in range(10):
        r = rig.step(ControlRequest(Command.CONTINUE))
        assert r.mode == "REPLANNING" and r.debug.hold_reason == "WAIT_REPLAN"
        assert r.replan_request is None
        assert float(np.linalg.norm(rig.sim.position - stop)) < .02
    r = rig.step(rig.update(resume_points(stop), 1.0, 3))
    assert r.success and r.mode == "TRACKING" and r.debug.active_path_id == 3


def test_g_new_update_replaces_the_pending_plan():
    rig = committed()
    r = rig.step(rig.update(FAR, .5, 2))
    assert r.mode == "BRAKING" and r.debug.pending_path_id == 2
    entry = r.debug.braking_start_speed
    for _ in range(3):
        r = rig.step()
    assert r.debug.braking_start_speed == pytest.approx(entry, abs=1e-9)
    r = rig.step(rig.update(TURN, .55, 3))
    assert r.mode == "BRAKING" and r.debug.pending_path_id == 3
    assert r.debug.active_path_id == 1 and r.debug.corridor_path_id == 1
    for _ in range(60):
        r = rig.step()
        if r.success:
            break
    else:
        pytest.fail("the newest candidate was never tried")
    assert r.debug.active_path_id == 3 and r.mode == "TRACKING"
    assert r.replan_request is None


def test_h_invalid_updates_never_brake():
    rig = committed()
    r = rig.step(rig.update(_arc_points([(0., 0.), (0., 12.)]), 3., 1))
    assert r.reason == Reason.ID_CONFLICT and r.mode == "TRACKING"
    assert r.debug.pending_path_id is None and r.replan_request is None
    r = rig.step(rig.update(_straight(8.), 3., 0))
    assert r.reason == Reason.STALE_UPDATE and r.mode == "TRACKING"
    r = rig.step(ControlRequest(Command.UPDATE, [[0., 0.]], _corridor(_straight(4.), 1.), 3))
    assert r.reason == Reason.INVALID_PLAN and r.mode == "TRACKING"
    assert r.debug.active_path_id == 1 and r.debug.pending_path_id is None
    assert r.replan_request is None


class Fake:
    status = 2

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
        if field == "x":
            return np.zeros(len(self.data["Q", k]))
        return np.zeros(len(self.data["R", k]))


def test_h_failed_brake_solve_never_fakes_a_stop(monkeypatch):
    rig = committed()
    fake = Fake()
    monkeypatch.setattr(solver, "hpipm_module", lambda: None)
    monkeypatch.setattr(solver, "_workspace", lambda *a: (fake, fake, fake))
    rig.ctl._cache.clear()
    r = rig.step(rig.update(FAR, .5, 2))
    assert r.reason == Reason.BRAKING and r.debug.fallback == "rollout"
    assert r.command_valid and float(np.linalg.norm(r.velocity[:2])) > .1
    assert r.debug.geometry_verified and r.debug.active_path_id == 1
    assert r.replan_request is None


def test_h_failed_brake_and_rollout_issue_no_command(monkeypatch):
    rig = committed()
    fake = Fake()
    monkeypatch.setattr(solver, "hpipm_module", lambda: None)
    monkeypatch.setattr(solver, "_workspace", lambda *a: (fake, fake, fake))
    monkeypatch.setattr(controller_module, "_verify_hold",
                        lambda *a, **k: SolveOutcome(False, Reason.QP_FAILED))
    rig.ctl._cache.clear()
    r = rig.step(rig.update(FAR, .5, 2))
    assert not r.command_valid and r.velocity is None
    assert r.reason == Reason.QP_FAILED and r.debug.active_path_id == 1
    assert r.debug.corridor_path_id == 1 and r.replan_request is None


def test_h_brake_infeasible_keeps_the_old_corridor():
    rig = committed()
    for _ in range(120):
        rig.step()
        if rig.sim.position[0] > 11.4:
            break
    else:
        pytest.fail("the vehicle never approached the end of the old path")
    r = rig.step(rig.update(FAR, .5, 2))
    assert r.reason == Reason.BRAKE_INFEASIBLE and r.mode == "BRAKING"
    assert r.command_valid and float(np.linalg.norm(r.velocity[:2])) > .1
    assert r.debug.active_path_id == 1 and r.debug.geometry_verified
    assert r.replan_request is None


def test_h_explicit_hover_wins_over_braking():
    rig = committed()
    assert rig.step(rig.update(TURN, .55, 2)).mode == "BRAKING"
    r = rig.step(ControlRequest(Command.HOVER))
    assert r.mode == "HOVERING" and r.debug.hold_reason == "USER_HOVER"
    assert r.debug.pending_path_id is None
