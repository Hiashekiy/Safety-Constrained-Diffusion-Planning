"""Panel-level integration with real HPIPM and deterministic planner outputs."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hpipm_python")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import panel_server as panel
from mpcc import MPCCController


def plan(start=0., length=1.):
    region = dict(A=[[1, 0], [-1, 0], [0, 1], [0, -1]],
                  bias=[start+length+1, 1-start, 1, 1])
    return dict(trajectory_m=[[start, 0.], [start+length, 0.]],
                arc_length=[0., length], regions=[region, region])


def test_panel_speed_limit():
    cfg = panel.mpcc_config(10., 30)
    assert cfg.v_max == cfg.c_max == cfg.nu_max == cfg.v_cruise == 10.
    assert cfg.a_max == cfg.r_max == 4.
    session = panel.LiveSession(panel.PanelCore(), .4, .1, 30)
    session._prepare()
    session.set_speed(10.)
    assert session._controller.cfg.v_cruise == 10.
    with pytest.raises(ValueError):
        session.set_speed(10.1)


def test_live():
    session = panel.LiveSession(panel.PanelCore(), .4, .1, 30)
    session._prepare()
    controller = session._controller
    assert isinstance(controller, MPCCController)
    session._goal_m = np.array([1., 0.])
    for i, start in enumerate([0., .1, 10.]):
        session._candidate = (panel.plan_update(plan(start), .1, i),
                              {"regions": [i]}, [start, 0.], [start+1, 0.])
        session._tick()
        if i == 0:
            session.set_speed(.6)
            for _ in range(6):
                session._tick()
        assert session._controller is controller
        assert session._regions_version == min(i+1, 2)
    session._tick()
    assert session._holding and session._regions == [1]
    assert session._controller.last_debug.command == "HOVER"
    assert session._log[-1]["adopted"] is False


def test_replay():
    core = panel.PanelCore()
    core.last_plan = plan()
    result = core.track()
    assert result["summary"]["finished"]
    assert result["steps"][-1]["reason"] == "FINISHED"
    assert all(step["on"] for step in result["steps"])
    assert np.linalg.norm(np.array(result["trail"][-1]) - [1., 0.]) < .15


def test_live_transition_overlay():
    from scripts.validate_mpcc_offline import _corridor
    session = panel.LiveSession(panel.PanelCore(), 2., .1, 30)
    session._prepare()
    session._velocity[:] = [2., 0.]
    session._goal_m = np.array([.8, 6.])
    for k in range(65):
        if k in (0, 4):
            points = np.array([[0., 0.], [12., 0.]]) if not k else np.array([[.8, 0.], [.8, 6.]])
            request = panel.ControlRequest(panel.Command.UPDATE, points, _corridor(points, 3. if not k else .55), k)
            session._candidate = (request, {"regions": [k]}, points[0], points[-1])
        session._tick()
        snap = session.snapshot()
        if k == 4:
            assert 30 <= snap["transition_steps"] <= 60
            assert snap["transition"]["switch"] is not None
            assert snap["transition"]["join"] == snap["prediction"][-1]
            assert "过渡" in snap["status"]
    assert snap["transition"] is None and snap["status"] == "跟踪中"
