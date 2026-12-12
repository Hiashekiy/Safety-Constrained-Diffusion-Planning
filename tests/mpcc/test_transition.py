"""Real HPIPM handover and interruption checks on a moving plant."""
import numpy as np
import pytest

from mpcc import (Command, ControlRequest, ControllerConfig, MPCCController,
                  Polyline, interval_violation, normalise_corridor)
from scripts.validate_mpcc_offline import VelocityLoopSim, _corridor

pytest.importorskip("hpipm_python")


def moving(enabled=True, speed=2.):
    cfg = ControllerConfig(transition_enabled=enabled, budget_ms=500., v_cruise=speed, v_max=10., c_max=10., nu_max=10.)
    ctl = MPCCController(cfg)
    sim = VelocityLoopSim([0., 0.], [speed, 0.], tau=cfg.tau)
    path = np.array([[0., 0.], [12., 0.]])
    old = ControlRequest(Command.UPDATE, path, _corridor(path, 5. if speed > 2. else 3.), 1)
    for i in range(4):
        r = ctl.step(sim.state(), old if not i else ControlRequest())
        assert r.success and not r.debug.transitioning
        sim.advance(r.velocity, cfg.dt)
    return ctl, sim, old, r.velocity[:2]


def turn(sim, angle, offset):
    path = sim.position + [offset, 0.] + np.outer([0., 6.], angle)
    return ControlRequest(Command.UPDATE, path, _corridor(path, .55), 2)


@pytest.mark.parametrize("angle,offset", [([1., 0.], 1.), ([0., 1.], 0.), ([-1., 0.], 0.)])
@pytest.mark.parametrize("speed", [2., 4.])
def test_transition(angle, offset, speed):
    ctl, sim, old, previous = moving(speed=speed)
    request = turn(sim, angle, offset)
    disabled, plant, _, _ = moving(False, speed)
    rejected = disabled.step(plant.state(), request)
    assert not rejected.success and rejected.command_valid
    tubes = [normalise_corridor(req.corridor, Polyline(req.trajectory).length, .001, .1)
             for req in (old, request)]
    owners = set()
    for k in range(110):
        # Retransmitting the accepted packet must not restart a transition.
        result = ctl.step(sim.state(), request if k in (0, 2) else ControlRequest())
        d = result.debug
        assert result.success and d.geometry_verified
        assert d.active_path_id == 2 and d.solver_status == 0
        if not k:
            steps = d.transition_steps
            assert ctl.cfg.horizon <= steps <= ctl.cfg.transition_max_steps
        assert d.transition_steps == max(0, steps - k)
        assert np.linalg.norm(result.velocity[:2] - previous) <= .40001
        previous = result.velocity[:2]
        if d.transitioning:
            assert not result.finished and d.direct_failure == rejected.reason
            owners.add(d.corridor_path_id)
            X = d.predicted_states
            for j, idx in enumerate(d.interval_regions):
                cell = tubes[int(j >= d.previous_intervals)].regions[idx]
                assert interval_violation(cell, X[:2, j], X[2:4, j],
                                          X[4:6, j+1], .1, .15) <= 1e-5
            assert abs(X[2:4, -1] @ [-angle[1], angle[0]]) <= .06001
        sim.advance(result.velocity, ctl.cfg.dt)
        if result.finished:
            break
    assert owners == {1, 2} and result.finished
    assert np.linalg.norm(sim.position - request.trajectory[-1]) < .15


def test_pause_resume_and_supersede():
    ctl, sim, old, _ = moving()
    r = ctl.step(sim.state(), turn(sim, [0., 1.], 1.))
    assert r.debug.transitioning
    sim.advance(r.velocity, .1)
    for _ in range(12):
        r = ctl.step(sim.state(), ControlRequest(Command.HOVER))
        assert r.success and not r.debug.transitioning and r.debug.corridor_path_id == 1
        sim.advance(r.velocity, .1)
    r = ctl.step(sim.state(), ControlRequest())
    assert r.success and r.debug.active_path_id == 2
    sim.advance(r.velocity, .1)
    r = ctl.step(sim.state(), ControlRequest(Command.UPDATE, old.trajectory, old.corridor, 3))
    assert r.success and r.debug.active_path_id == 3 and not r.debug.transitioning


def test_disconnected():
    ctl, sim, _, _ = moving()
    r = ctl.step(sim.state(), turn(sim, [0., 1.], 30.))
    assert not r.success and r.command_valid
    assert r.debug.active_path_id == 1 and r.debug.fallback == "brake"
    assert not r.debug.transitioning
