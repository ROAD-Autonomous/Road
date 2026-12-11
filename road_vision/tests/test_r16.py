"""R16: CARLA R16 laptop fixes on b100ed4 (route_ppt t 15-36 s, route9 t 7-76 s) and the route9 replay root causes
(lane jogs at junction entries, lane-change detection, replay lane grid, per-turn replay). Tested without CARLA
(CARLA 미검증)."""
import math
import numpy as np
import pytest
from road_vision import config as C
from road_vision.control import junction as J, lane_change as LC
from eval import carla_route as CR
from carla_bridge import adapter as A, config as K


def _turn(jn, deg=90.0, L=20.0, psi_end=None, odo_end=None):
    """Drive a left geo hint into TURN; return (psi0, theta)."""
    jn.update(dict(kind="left", d_m=5.0, deg=deg, len_m=L), None, 0.0, 0.0, 0.0)
    jn.update(dict(kind="left", d_m=-C.CAM_FWD - 1.0, deg=deg, len_m=L), None, 0.0, 0.0, 6.0)
    assert jn.state == "TURN"
    return jn.psi0, math.radians(deg)


def test_hint_exit_needs_80_percent_yaw_and_exit_road_heading_is_nav():
    jn = J.Junction(); psi0, th = _turn(jn)
    h = dict(kind="left", d_m=-C.CAM_FWD - 1.0, deg=90.0, len_m=20.0)
    jn.update(h, None, 0.0, 0.7 * th, 30.0)                              # arc driven, 70 % yaw
    jn.update(dict(kind="right", d_m=31.0, deg=90.0, len_m=20.0), None, 0.0, 0.7 * th, 30.5)   # next hint (CARLA R16 t 28)
    assert jn.state == "TURN"
    jn.update(dict(kind="right", d_m=30.5, deg=90.0, len_m=20.0), None, 0.0, 0.85 * th, 31.0)
    jn.update(dict(kind="right", d_m=62.0, deg=90.0, len_m=20.0), None, 0.0, 0.85 * th, 31.5)
    assert jn.state == "REACQ"
    jn2 = J.Junction(); psi0, th = _turn(jn2)                            # early exit on an exit lane 10 deg off the nav
    fit = np.array([0.0, math.tan(math.radians(3.0)), 0.0])
    for k in range(5):
        jn2.update(h, fit, 1.0, 0.95 * th, 22.0 + 0.5 * k)
        if jn2.state == "LANE":
            break
    assert jn2.state == "LANE" and jn2.road_psi == pytest.approx(psi0 + th)   # nav heading, not the fit's


def test_post_turn_lane_width_probation():
    jn = J.Junction(); psi0, th = _turn(jn)
    h = dict(kind="left", d_m=-C.CAM_FWD - 1.0, deg=90.0, len_m=20.0)
    fit = np.zeros(3)
    for k in range(5):                                                   # curb line + sidewalk edge: 4.6 m wide
        jn.update(h, fit, 1.0, th, 25.0 + k, pair_w=4.6, check_w=True)
    assert jn.state in ("TURN", "REACQ")                                 # not accepted as the exit lane
    for k in range(5):
        jn.update(h, fit, 1.0, th, 30.0 + k, pair_w=3.3, check_w=True)
    assert jn.state == "LANE"
    for k in range(J.POST_N):                                            # in LANE, 30 m probation: back to REACQ
        jn.update(None, fit, 1.0, th, 36.0 + k, pair_w=None, check_w=True)
    assert jn.state == "REACQ" and jn.psi_tgt == pytest.approx(psi0 + th)


def test_lane_change_rejects_fit_jumps_but_keeps_line_crossing():
    lc = LC.LaneChange()
    c, _ = lc.update(dict(kind="left", d_m=-1.0), np.zeros(3), 8.0, 0.0)
    assert lc.state == "SHIFT"
    c, _ = lc.update(dict(kind="left", d_m=-1.4), np.array([0.0, 0.0, -3.7]), 8.0, 0.4)   # CARLA R16 t 17: -3.7 m
    assert c is None
    c, _ = lc.update(dict(kind="left", d_m=-1.8), np.array([0.0, 0.0, 0.1]), 8.0, 0.8)
    assert c is not None
    c, _ = lc.update(dict(kind="left", d_m=-2.2), np.array([0.0, 0.0, 0.1 + C.LANE_W]), 8.0, 1.2)   # crossed the line
    assert c is not None


def test_stop_manager_stops_only_in_a_validated_lane():
    det = type("D", (), {"detect": lambda self, b: None})()
    sm = CR.StopManager([("stop2", 105.0)], 100.0, 5.0, detector=det)
    sm.state = "APPROACH"; sm.cur = dict(id="stop2")
    v, s, states = 1.5, 0.0, set()
    for k in range(600):
        a = sm.step(None, v, C.DT, k * C.DT, may_stop=False)
        states.add(sm.state)
        v = max(0.0, v + (a or 0.0) * C.DT)
    assert "DWELL" not in states and sm.records and sm.records[0].get("skipped")


def test_ped_behind_any_y_green_box_and_sidewalk():
    from road_vision.control import planner as P
    class T:                                                             # CARLA R16 route9 t 8: Z -7.6, Y -1.35
        Y, dY, Z, misses, box = -1.35, 0.33, -7.6, 0, (100, 100, 20, 50)
        st, appr_n = None, 99
    class Plant(T):
        Y, dY, Z, green = -0.5, 0.0, 6.0, 0.8
    img = np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8); img[:, :] = (40, 160, 40)   # BGR green
    assert P._green_share(img, (10, 10, 20, 20)) > P.GREEN_MAX
    out = {}
    for opt in (False, True):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, ped_far_gate=opt, ped_behind_gate=True)
        out[opt] = (P.Controller(10.0)._ped_conflict(T(), 3.0)[0], P.Controller(10.0)._ped_conflict(Plant(), 3.0)[0])
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    assert out[False] == (True, True) and out[True] == (False, False)


def test_yellow_rule_overrides_a_junction_hold():
    from road_vision.control import planner as P
    from tests.test_r15 import _road_img
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, junction=True, yellow_rule=True)
    try:
        ctl = P.Controller(10.0); ctl.jn = J.Junction(); ctl.jpsi = 0.3
        ctl.jn.state = "TURN"; ctl._yellow_rule(_road_img(-2.6), None, 0.1)
        ctl.jn.state = "HOLD"                                            # CARLA R16 route9 t 28-56 s, overlay_044
        for _ in range(P.YEL_N):
            c, v = ctl._yellow_rule(_road_img(-2.6), None, 0.2, np.zeros(3))
        assert v == P.YEL_V and float(np.polyval(c, 8.0)) < -3.5 and ctl.jn.psi_tgt == pytest.approx(0.3, abs=0.05)
        assert not ctl.stop_lane_ok()
    finally:
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)


def test_route9_lane_jog_is_a_lane_change_and_announced_before_the_turn():
    pts, _, _ = CR.load_ppt(CR.ROUTE9_PATH)
    rp, n = CR.loop_points(pts, 1, 53.0)
    r = A.RouteFrame(rp); s0 = r.s[n]
    turns = CR.route_turns(r); lcs = CR.route_lane_changes(r, turns)
    jog = [l for l in lcs if abs(l[0] - s0 - 607) < 3]
    assert jog and jog[0][2] == "right"
    nav = CR.lc_nav_hints(lcs, turns)
    t617 = [t for t in turns if abs(t[0] - s0 - 617) < 3][0]
    assert nav[lcs.index(jog[0])][0] == pytest.approx(t617[0] - CR.LC_DONE_M)
    for k in ("post_turn_w",):
        assert K.CARLA_OPTS[k] and not C.OPTS_DEFAULT.get(k)


def test_replay_lane_grid_follows_the_route_lane():
    from eval import route9_replay as RR
    q = np.arange(0.0, 400.0, 0.1)
    lcs = [(50.0, 60.0, "left", 2.7), (250.0, 260.0, "left", 3.1)]
    n, w = RR.lane_shift(lcs, q, [(100.0, 120.0, "right", 90.0)])
    i = int(300 / 0.1)
    assert n[i] == pytest.approx(2.0) and w[i] == pytest.approx(3.1)    # the route is in lane j = n: offset 0
    assert w[int(80 / 0.1)] == pytest.approx(2.7) and w[int(150 / 0.1)] == pytest.approx(3.1)
