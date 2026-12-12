from types import SimpleNamespace
import pytest
from carla_bridge.quad_cam import traffic_strip
from carla_bridge.route9_scenarios import Route9ScenarioManager


def test_strip():
    track = SimpleNamespace(Z=10., dZ=-7., misses=0)
    dbg = dict(lead=track, brake_command=.8, traffic_event="cut_in")
    assert traffic_strip(dbg).shape == (62,960,3)
    assert traffic_strip(dbg)[0,0,2] == 255
    track.misses = 1
    assert (traffic_strip(dbg)[0,0] == traffic_strip({})[0,0]).all()


@pytest.mark.parametrize("combo,spawn,command,expected", [
    (False, True, .4, "PASS"), (True, True, .4, "PASS"),
    (True, False, .4, "FAIL"), (True, True, 0., "FAIL")])
def test_s9_modes(combo,spawn,command,expected):
    mgr = Route9ScenarioManager(None,None,None,s9_brake=combo)
    mgr._step_boarding = lambda *a, **kw: None
    mgr._spawn_vehicle = lambda *a, **kw: object() if spawn else None
    mgr._move_actor = lambda *a, **kw: None
    phases = set()
    for n in range(400):
        t = n*.05
        mgr.step(t,.05,min(1682.,1660.+10*t),5.,stop_records=[],
                 dbg=dict(brake_src="lead",brake_command=command))
        if "S9" in mgr._done:
            break
        phases.add(mgr._active["S9"]["phase"])
    assert ("BRAKE" in phases) == combo
    assert mgr.summary()["scenarios"]["S9"]["status"] == expected
