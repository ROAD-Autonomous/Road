"""R15: closed-loop junction turn (nav angle + odometry yaw + exit-lane reacquisition) and the CARLA R15 laptop fixes
(e458136 route_ppt, a04d932 route9): one TURN per hint, lane change by odometry when the fit is lost, yellow centre
line on the left, tl stop-hold timeouts, far / pole ped gate. Tested without CARLA (CARLA 미검증)."""
import math
from collections import deque
import numpy as np
import pytest
import cv2
from road_vision import config as C
from road_vision.control import junction as J, lane_change as LC
from road_vision.perception import centerline as CL, distance as D
from eval import carla_route as CR
from carla_bridge import adapter as A, config as K


def _route_ppt():
    pts, _, _ = CR.load_ppt(CR.ROUTE_PATH)
    rp, n = CR.loop_points(pts, 1, 47.0)
    return A.RouteFrame(rp)


def test_turn_hint_carries_road_to_road_angle_and_arc():
    r = _route_ppt()
    turns = CR.route_turns(r)
    assert [k for *_, k, _ in turns] == ["left", "left"]
    for a, b, _, deg in turns:
        assert 80.0 <= deg <= 100.0 and 10.0 <= b - a <= 40.0
    h = CR.TurnHints(turns, turns[0][0] - 20.0).step(0.0, C.DT)
    assert h["kind"] == "left" and h["deg"] == turns[0][3] and h["len_m"] == pytest.approx(turns[0][1] - turns[0][0])
    lcs = CR.route_lane_changes(r, turns)
    assert "deg" not in CR.TurnHints(lcs, lcs[0][0] - 5.0, geo=False).step(0.0, C.DT)   # lane-change hints: no geometry


def _drive(jn, hint_fn, fit_fn, n, v=4.0):
    """Ideal kinematic bus (no lag) through Junction.update: returns the odometry yaw history and the states."""
    psi = odo = 0.0; hist = []
    for k in range(n):
        kap, _ = jn.update(hint_fn(odo), fit_fn(odo, psi), 1.0, psi, odo)
        psi += v * (kap or 0.0) * C.DT; odo += v * C.DT
        hist.append((odo, psi, jn.state))
    return hist


def test_closed_loop_turn_ends_at_the_nav_angle_and_drives_one_turn_per_hint():
    deg, L, s0 = 82.0, 20.0, 30.0
    hint = lambda odo: dict(kind="left", d_m=s0 - odo - C.CAM_FWD, deg=deg, len_m=L) if odo < s0 + L + 20 else None
    exit_seen = lambda odo, psi: (np.array([0.0, math.tan(math.radians(deg) - psi), 0.0])
                                  if abs(math.radians(deg) - psi) < math.radians(8) else None)
    jn = J.Junction()
    hist = _drive(jn, hint, lambda odo, psi: None if odo > 10 else np.zeros(3), 1200)
    turned = [p for _, p, st in hist if st == "TURN"]
    assert turned and math.degrees(max(p for _, p, _ in hist)) == pytest.approx(deg, abs=4.0)   # not 112 deg (CARLA R15)
    jn2 = J.Junction()                                                  # early exit on the exit lane -> LANE, and the
    hist2 = _drive(jn2, hint, exit_seen, 1200)                          # same hint (d < 0) must not start a 2nd TURN
    sts = [st for *_, st in hist2]
    entries = sum(1 for a, b in zip(sts, sts[1:]) if a != "TURN" and b == "TURN")
    assert entries == 1 and math.degrees(hist2[-1][1]) == pytest.approx(deg, abs=8.0)


def test_lane_change_heading_offset_and_hold():
    lc = LC.LaneChange()
    assert lc.heading_offset(0.0) == 0.0
    lc.update(dict(kind="left", d_m=-1.0), np.zeros(3), 8.0, 0.0, hold=True)
    assert lc.state == "IDLE"                                           # R15: not during a junction turn
    lc.update(dict(kind="left", d_m=-1.0), np.zeros(3), 8.0, 0.0)
    assert lc.state == "SHIFT" and lc.heading_offset(lc.ls / 2) > 0.05 # left: positive heading off the lane
    jn = J.Junction(); road = np.zeros(3)
    for k in range(40):
        jn.update(None, road, 1.0, 0.0, 0.5 * k)
    dp = lc.heading_offset(lc.ls / 2)
    kap, _ = jn.update(dict(kind="left", d_m=30.0), None, 0.0, 0.0, 20.5, lc=True, lc_dpsi=dp)   # fit lost in the shift
    assert jn.state == "HOLD" and kap == pytest.approx(J.K_PSI * dp)    # held heading = road + lane-change heading


def _road_img(y_yellow):
    img = np.full((C.IMG_H, C.IMG_W, 3), 90, np.uint8)
    pts = [D.ground_to_pixel(X, Y) for X, Y in ((6.0, y_yellow + 0.1), (30.0, y_yellow + 0.1), (30.0, y_yellow - 0.1),
                                                (6.0, y_yellow - 0.1))]
    cv2.fillPoly(img, [np.int32(pts)], (0, 200, 255))                   # BGR yellow
    return img


def test_yellow_line_side():
    for y in (2.0, -2.5):
        yl = CL.yellow_line(_road_img(y))
        assert yl is not None and yl["y8"] == pytest.approx(y, abs=0.25) and abs(yl["slope"]) < 0.05
    assert CL.yellow_line(np.full((C.IMG_H, C.IMG_W, 3), 90, np.uint8)) is None


def test_yellow_rule_after_turn_steers_back_right():
    from road_vision.control import planner as P
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, junction=True, yellow_rule=True)
    try:
        ctl = P.Controller(10.0); ctl.jn = J.Junction()
        img = _road_img(-2.5)                                            # yellow on the RIGHT: oncoming lane
        ctl.jn.state = "TURN"; ctl._yellow_rule(img, np.zeros(3), 0.1)
        ctl.jn.state = "LANE"
        outs = [ctl._yellow_rule(img, np.zeros(3), None) for _ in range(P.YEL_N)]
        c, v = outs[-1]
        assert v == P.YEL_V and float(np.polyval(c, 8.0)) == pytest.approx(-2.5 - C.LANE_W / 2, abs=0.3)
        ok = P.Controller(10.0); ok.jn = J.Junction(); ok._jprev = "TURN"   # yellow on the left: fit kept
        img2 = _road_img(2.0)
        for _ in range(5):
            c2, v2 = ok._yellow_rule(img2, np.zeros(3), None)
        assert v2 is None and float(np.polyval(c2, 8.0)) == 0.0
    finally:
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)


def test_tl_hold_max_releases(monkeypatch):
    from road_vision.control import planner as P
    monkeypatch.setattr(P, "detect_tl", lambda img, y_h: dict(color="yellow", box=(91, 111, 14, 25), Z=11.8))
    monkeypatch.setattr(P, "detect_stop_line", lambda img, lc, y_h: None)
    img = np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8)
    out = {}
    for mx in (None, 60.0):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, tl_hold_max_s=mx)
        ctl = P.Controller(10.0)
        ctl.tl = dict(hist=deque(["yellow"] * ctl.TL_N, maxlen=ctl.TL_N), lost=0, col="yellow", d=1.5, meas=True, go=False)
        n = 0
        for k in range(int(61.0 / C.DT)):
            r = ctl._tl_logic(img, 0.0, C.DT, None, C.CY)
            n += r[0] is None
        out[mx] = n
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    assert out[None] == 0 and out[60.0] >= 1                            # sim default unchanged; CARLA releases


def test_ped_far_gate_and_pole():
    from road_vision.control.planner import Controller
    class T:                                                            # R15 t 2.5: Z 6.7, Y 6.34, dY -0.94
        Y, dY, Z, misses, box = 6.34, -0.94, 6.7, 0, (100, 100, 20, 50)
        st, appr_n = None, 99
    class Pole(T):
        Y, box = 2.4, (100, 100, 6, 60)
    out = {}
    for opt in (False, True):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, ped_far_gate=opt, ped_young_wait=False, ped_static=False)
        out[opt] = (Controller(10.0)._ped_conflict(T(), 8.0)[0], Controller(10.0)._ped_conflict(Pole(), 8.0)[0])
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    assert out[False] == (True, True) and out[True] == (False, False)


def test_carla_opts_r15_and_route9_tl_off():
    from eval import carla_run as R
    for k in ("yellow_rule", "ped_far_gate", "tl_noev_s", "tl_hold_max_s"):
        assert K.CARLA_OPTS[k] and not C.OPTS_DEFAULT.get(k)            # sim defaults unchanged
    sc = R.route9()
    assert {**C.OPTS_DEFAULT, **K.CARLA_OPTS, **sc["opts"]}["tlight"] is False   # e458136+: no tl stop logic on route9


def test_route_ppt_kinematic_replay_closed_loop_turns():
    from eval import route9_replay as RR
    r = RR.run("ideal", True, cam_fwd=7.751, path=CR.ROUTE_PATH, lead_m=47.0)
    assert r["completed"] and r["turns_passed"] == 2                    # e458136 junction, same harness: 0 / 2 (off at 127 m)


def test_brake_reason_never_empty():
    from carla_bridge.adapter import brake_reason, control_from_cmd
    for v in (0.0, 0.02, 3.0):
        for acc in (-3.0, -0.6, -0.2, -0.0, 0.0, 0.1, 2.0):
            for psrc in (None, "ped"):
                for asrc in (None, "junction", "stop_mgr"):
                    th, br, st = control_from_cmd(0.0, acc, 70.0, v)
                    r = brake_reason(psrc if acc < -0.5 else None, asrc, br, acc)
                    assert br <= 0.0 or r, (v, acc, psrc, asrc)
    assert brake_reason(None, "stop_mgr", 1.0, -0.0) == "hold(stop_mgr)"


def test_stop_manager_creeps_from_standstill_inside_2m():
    """CARLA R15 route9 t 24-33.6 s: APPROACH, d between STOP_TOL and 2 m, v 0 -> a = -0.0 -> adapter brake 1.0 forever."""
    sm = CR.StopManager([("stop2", 101.5)], 100.0, 5.0, detector=type("D", (), {"detect": lambda self, b: None})())
    sm.state = "APPROACH"; sm.cur = dict(id="stop2")
    a = sm.step(None, 0.0, C.DT, 0.0)
    assert a is not None and a > 0.5                                    # creeps on (was -0.0)
    v, s = 0.0, 0.0
    for k in range(400):                                                # and reaches DWELL
        a = sm.step(None, v, C.DT, k * C.DT)
        if sm.state == "DWELL":
            break
        v = max(0.0, v + (a or 0.0) * C.DT)
    assert sm.state == "DWELL"


def test_turn_ends_when_the_hint_moves_on_left_and_right():
    for kind in ("left", "right"):
        jn = J.Junction()
        h = dict(kind=kind, d_m=-9.0)                                   # old-style hint (no geometry): fixed arc
        jn.update(dict(kind=kind, d_m=5.0), None, 0.0, 0.0, 0.0)
        jn.update(h, None, 0.0, 0.0, 14.0)
        assert jn.state == "TURN"
        jn.update(dict(kind="right", d_m=-10.0), None, 0.0, 0.05, 15.0)
        jn.update(dict(kind="right", d_m=31.8), None, 0.0, 0.1, 16.0)  # nav moved on to the next turn
        assert jn.state == "REACQ"
