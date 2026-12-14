"""Panel-level integration with real HPIPM and deterministic planner outputs.

The panel lives in the installable package, so these tests import it the way an
installed user does rather than reaching into `scripts/`.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hpipm_python")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "packages" / "gauge_planner"))

from gauge_planner.control import PlanCandidate, controller_config, update_request
from gauge_planner.mpcc import Command, ControlRequest, MPCCController
from gauge_planner.panel import LiveSession, PanelCore


def plan(start=0., length=1.):
    region = dict(A=[[1, 0], [-1, 0], [0, 1], [0, -1]],
                  bias=[start+length+1, 1-start, 1, 1])
    return dict(trajectory_m=[[start, 0.], [start+length, 0.]],
                arc_length=[0., length], regions=[region, region])


def test_panel_speed_limit():
    cfg = controller_config(10., 30)
    assert cfg.v_max == cfg.c_max == cfg.nu_max == cfg.v_cruise == 10.
    assert cfg.a_max == cfg.r_max == 4.
    session = LiveSession(PanelCore(), .4, .1, 30)
    session._prepare()
    session.set_speed(10.)
    assert session._controller.cfg.v_cruise == 10.
    with pytest.raises(ValueError):
        session.set_speed(10.1)


def test_live_adopts_each_candidate():
    session = LiveSession(PanelCore(), .4, .1, 30)
    session._prepare()
    controller = session._controller
    session._goal_m = np.array([12., 0.])
    for i, start in enumerate([0., .1]):
        session._candidate = (update_request(plan(start), .1, i),
                              PlanCandidate.from_plan(plan(start)),
                              [start, 0.], [start+1, 0.])
        session._tick()
        assert session._controller is controller
        assert session._regions_version == min(i+1, 2)
        assert session._pending is None
        snap = session.snapshot()
        assert snap["mode"] == "TRACKING" and snap["switch"] is None
        assert snap["status"] == "跟踪中"
    assert [entry["adopted"] for entry in session._log] == [True, True]


def test_replay():
    core = PanelCore()
    core.last_plan = plan()
    result = core.track()
    assert result["summary"]["finished"]
    assert result["steps"][-1]["reason"] == "FINISHED"
    assert all(step["on"] for step in result["steps"])
    assert np.linalg.norm(np.array(result["trail"][-1]) - [1., 0.]) < .15


def test_live_braking_overlay_and_stop_adoption():
    from scripts.validate_mpcc_offline import _arc_points, _corridor
    session = LiveSession(PanelCore(), 2., .1, 30)
    session._prepare()
    session._position[:] = np.array([.8, 0.])
    session._velocity[:] = np.array([2., 0.])
    session._goal_m = np.array([2.2, 20.])
    straight = _arc_points([(0., 0.), (12., 0.)])
    first = ControlRequest(Command.UPDATE, straight, _corridor(straight, 3.), 1)
    session._candidate = (first, PlanCandidate.from_plan(plan(0., 12.)),
                          np.array([0., 0.]), np.array([12., 0.]))
    session._tick()
    assert session.snapshot()["mode"] == "TRACKING"
    turn = _arc_points([(2., 0.), (2., 6.)])
    second = ControlRequest(Command.UPDATE, turn, _corridor(turn, .55), 2)
    session._candidate = (second, PlanCandidate.from_plan(plan(2., 6.)), turn[0], turn[-1])
    session._tick()
    snap = session.snapshot()
    assert snap["mode"] == "BRAKING" and snap["stopping_for_update"] is True
    assert snap["switch"] is not None and snap["switch"]["cause"]
    assert "沿旧轨迹制动" in snap["status"]
    assert session._pending is not None and snap["regions_version"] == 1
    for _ in range(60):
        session._tick()
        snap = session.snapshot()
        if session._pending is None:
            break
    assert session._pending is None
    assert snap["status"] == "跟踪中" and snap["switch"] is None
    assert snap["regions_version"] == 2
    assert any("停稳后接入" in entry["reason"] for entry in session._log)
    assert session._position[0] > 1.4

def test_live_stall_replans_from_rest(monkeypatch):
    from gauge_planner.mpcc.solver import SolveOutcome
    session = LiveSession(PanelCore(), .4, .1, 30)
    session._prepare()
    session._goal_m = np.array([1., 0.])
    session._candidate = (update_request(plan(), .1, 1), PlanCandidate.from_plan(plan()),
                          [0., 0.], [1., 0.])
    session._tick()
    calls = []
    monkeypatch.setattr(session, "_queue_plan", lambda: calls.append(session._position.copy()))
    with monkeypatch.context() as patch:
        patch.setattr(session._controller, "_track", lambda *args:
                      SolveOutcome(False, "HARD_VIOLATION", "interval check"))
        for _ in range(session._config.stop_confirm_cycles - 1):
            session._tick()
        assert not calls
        for _ in range(10):
            session._tick()
        assert len(calls) == 1
        assert "interval check" in session._log[-1]["reason"]
    session._candidate = (update_request(plan(), .1, 2), PlanCandidate.from_plan(plan()),
                          calls[0], [1., 0.])
    session._tick()
    assert session._stall_cycles == 0 and session._replans == 2
    assert session._velocity[0] > 0


def test_live_timeout_freezes_then_resumes(monkeypatch):
    session = LiveSession(PanelCore(), .4, .1, 30)
    session._prepare()
    session._candidate = (update_request(plan(), .1, 1), PlanCandidate.from_plan(plan()),
                          [0., 0.], [1., 0.])
    session._tick()
    position = session._position.copy()
    with monkeypatch.context() as patch:
        patch.setattr(session._controller, "_elapsed", lambda: 1000.)
        session._tick()
        session._tick()
        assert np.array_equal(position, session._position)
        with pytest.raises(RuntimeError, match="TIMEOUT"):
            session._tick()
    session._tick()
    assert session._timeouts == 0 and session._position[0] > position[0]
