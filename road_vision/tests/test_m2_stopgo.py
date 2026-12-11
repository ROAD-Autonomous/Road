"""M2: stop/go rule outside the waypoint head (control/stopgo.py, OPTS stopgo default off) and its offline stop finder."""
import json
import numpy as np
from road_vision import config as C
from road_vision.control import stopgo as SG


def run(sg, seq, dt=0.1):
    """seq: list of (v, at_stop, blocked) per step -> list of states."""
    return [sg.step(dt, v, a, b) for v, a, b in seq]


def test_opt_default_off_and_constants_match_planner():
    from road_vision.control import planner as P
    from train.wp import traj as TJ
    assert C.OPTS_DEFAULT["stopgo"] is False
    assert (SG.DWELL_S, SG.CLEAR_S, SG.STOP_V) == (P.DWELL_MIN_S, P.DEPART_CLEAR_S, TJ.STOP_V)


def test_departs_after_dwell_when_clear():
    sg = SG.StopGo()
    st = run(sg, [(5.0, False, False)] * 3 + [(0.0, True, False)] * 40)
    assert st[2] == "DRIVE" and st[3] == "DWELL"
    go = st.index("GO")
    assert abs((go - 3) * 0.1 - SG.DWELL_S) < 0.15        # GO once dwell reached (clear the whole time)


def test_not_stopped_or_not_at_stop_never_dwells():
    assert set(run(SG.StopGo(), [(0.0, False, False)] * 50)) == {"DRIVE"}
    assert set(run(SG.StopGo(), [(2.0, True, False)] * 50)) == {"DRIVE"}


def test_only_vision_vetoes_and_needs_clear_time():
    sg = SG.StopGo()
    seq = [(0.0, True, False)] + [(0.0, True, True)] * 60 + [(0.0, True, False)] * 20
    st = run(sg, seq)
    assert "GO" not in st[:61]                            # dwell long over, still held while blocked
    go = st.index("GO")
    assert abs((go - 60) * 0.1 - SG.CLEAR_S) < 0.15         # then departs after CLEAR_S of clear path


def test_go_returns_to_drive_after_leaving_the_stop():
    sg = SG.StopGo()
    st = run(sg, [(0.0, True, False)] * 40 + [(1.0, True, False)] * 3 + [(3.0, False, False)])
    assert st[-2] == "GO" and st[-1] == "DRIVE"


def test_at_stop_window():
    assert SG.at_stop(100.0 - SG.AT_STOP_BEFORE_M, [100.0]) and SG.at_stop(100.0 + SG.AT_STOP_AFTER_M, [100.0])
    assert not SG.at_stop(100.0 - SG.AT_STOP_BEFORE_M - 0.1, [100.0]) and not SG.at_stop(None, [100.0])


def test_path_blocked_cues():
    assert SG.path_blocked() == (False, [])
    assert SG.path_blocked([dict(Z_ground=SG.VETO_Z + 5, clipped=False)])[0] is False
    assert SG.path_blocked([dict(Z_ground=SG.VETO_Z - 1, clipped=False)])[0] is True
    assert SG.path_blocked([dict(Z_ground=None, clipped=True)])[0] is True
    assert SG.path_blocked(persons=[dict(Z=6.0, Y=C.CORRIDOR_HALF + 1.0)])[0] is False
    assert SG.path_blocked(persons=[dict(Z=6.0, Y=0.2)])[0] is True
    free = np.ones((C.IMG_H, C.IMG_W), bool)
    assert SG.path_blocked(drivable=free)[0] is False
    assert SG.path_blocked(drivable=np.zeros_like(free))[1][0][0] == "drivable"


def test_drivable_rows_sees_a_box_in_the_corridor():
    from road_vision.perception.distance import ground_to_pixel
    m = np.ones((C.IMG_H, C.IMG_W), bool)
    u, v = ground_to_pixel(np.array([8.0]), np.array([0.0]))
    m[int(v[0]) - 3: int(v[0]) + 3, :] = False             # an obstacle band across the image at ~8 m
    rows = SG.drivable_rows(m)
    assert rows.min() < SG.ROW_FREE_MIN and rows.max() == 1.0


def test_stop_events_censoring():
    from train.wp.stopgo_offline import stop_events
    L = [dict(route_s=s, v=v) for s, v in [(80, 5), (95, 1), (98, 0.1), (98.5, 0.0), (99, 2), (120, 6), (195, 0.0)]]
    ev = stop_events(L, [100.0, 200.0], SG)
    assert ev == [(2, 3, False), (6, 6, True)]


def _s5():
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from sim.world import Bus, Renderer, EGO_D, CAM_FWD, render_mirror
    from sim.scenarios import s5_board_depart
    from road_vision.control.planner import Controller
    sc = s5_board_depart(False); x, y, p = sc["road"].pose(sc["stop_s"] - CAM_FWD, EGO_D)
    bus, rend = Bus(x, y, p, 0.0), Renderer(sc["road"], sc["stop_s"], sc["seed"], False, [], [])
    ctl = Controller(sc["cruise"], sc["commands"]); ctl.state = "STOPPED"
    return lambda: render_mirror(rend, bus, sc["stop_s"], 0.0, sc["riders"]), sc, ctl


def test_planner_opt_stopgo_dwell_and_vision_veto():
    old = C.OPTS["stopgo"]; C.OPTS["stopgo"] = True
    try:
        mir, sc, ctl = _s5()                                  # passengers in the door area: mirror vision vetoes
        for _ in range(120):
            ctl._depart_logic(mir(), 0.05)
        assert ctl.state == "STOPPED" and not ctl.departed
        mir, sc, ctl = _s5()
        for r in sc["riders"]:
            r.boarded = True
        n = 0
        while not ctl.departed and n < 200:
            ctl._depart_logic(mir(), 0.05); n += 1
        assert ctl.departed and abs(n * 0.05 - SG.DWELL_S) < 0.2   # clear: departs at the dwell
        mir, sc, ctl = _s5()
        for r in sc["riders"]:
            r.boarded = True

        class Lead:
            Z = 7.0
        ctl.tracker.lead = lambda: Lead()                     # a lead vehicle 7 m ahead: forward vision vetoes
        for _ in range(200):
            ctl._depart_logic(mir(), 0.05)
        assert not ctl.departed and ctl.stopgo_why[0][0] == "vehicle"
    finally:
        C.OPTS["stopgo"] = old
