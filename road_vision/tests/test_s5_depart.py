"""S5: the controller must not depart while a waiting passenger is visible in the mirror camera, and must depart
once the door area and adjacent lane are clear (after the minimum dwell)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.world import Bus, Renderer, EGO_D, CAM_FWD, render_mirror
from sim.scenarios import s5_board_depart
from road_vision.control.planner import Controller

def _setup():
    sc = s5_board_depart(False)
    road = sc["road"]
    x, y, p = road.pose(sc["stop_s"] - CAM_FWD, EGO_D)
    bus = Bus(x, y, p, 0.0)
    rend = Renderer(road, sc["stop_s"], sc["seed"], False, [], [])
    ctl = Controller(sc["cruise"], sc["commands"])
    ctl.state = "STOPPED"
    return sc, bus, rend, ctl

def test_no_departure_with_passenger():
    sc, bus, rend, ctl = _setup()
    for _ in range(120):                                   # 6 s, passengers standing
        ctl._depart_logic(render_mirror(rend, bus, sc["stop_s"], 0.0, sc["riders"]), 0.05)
    assert ctl.state == "STOPPED" and not ctl.departed

def test_departs_when_clear():
    sc, bus, rend, ctl = _setup()
    for r in sc["riders"]:
        r.boarded = True
    for _ in range(120):
        ctl._depart_logic(render_mirror(rend, bus, sc["stop_s"], 0.0, sc["riders"]), 0.05)
    assert ctl.departed
