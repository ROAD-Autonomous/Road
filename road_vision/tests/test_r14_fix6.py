"""R14-5/6 fixes from the CARLA R14 laptop run (route_ppt / route_ppt_noridge, 2bb9cfd): lane change before the left
turn, road-heading memory in HOLD, traffic-light stop-hold deadlock, coasting ped track behind the bus front, TL OFF +
signals green on route rows. Tested without CARLA (CARLA 미검증)."""
import math
import numpy as np
import pytest
from road_vision import config as C
from road_vision.control import junction as J, lane_change as LC
from eval import carla_route as CR
from carla_bridge import adapter as A, config as K


def test_route_ppt_lane_change_before_left_turn():
    pts, _, _ = CR.load_ppt(CR.ROUTE_PATH)
    rp, n = CR.loop_points(pts, 1, 47.0)
    r = A.RouteFrame(rp)
    lcs = CR.route_lane_changes(r)
    turns = CR.route_turns(r)
    assert [k for *_, k, _ in lcs] == ["left", "left"]
    for (a, b, _, off), (ts, *_r) in zip(lcs, turns):                  # one lane left, ending 15-30 m before each left turn
        assert 2.5 <= off <= 4.8 and 10.0 <= ts - b <= 30.0


def test_lane_change_ramp_reset_and_settle():
    lc, base = LC.LaneChange(), np.array([0.0, 0.0, 0.0])
    v, odo, out = 8.0, 0.0, []
    ls = float(np.clip(v * LC.LC_T, LC.LS_MIN, LC.LS_MAX))
    c, rst = lc.update(dict(kind="left", d_m=ls / 2 - LC.LEAD_M + 1.0), base, v, odo)
    assert lc.state == "IDLE" and c[2] == 0.0                          # too early
    resets = 0
    for k in range(200):
        c, rst = lc.update(dict(kind="left", d_m=ls / 2 - LC.LEAD_M - 0.4 * k), base, v, odo)
        out.append(c[2]); resets += rst; odo += 0.4
        if lc.state == "SETTLE":
            break
    assert out == sorted(out) and out[-1] == pytest.approx(C.LANE_W) and resets == 1
    old = np.array([0.0, 0.0, -C.LANE_W])                              # detector still on the old lane: shift kept
    c, _ = lc.update(None, old, v, odo)
    assert lc.state == "SETTLE" and c[2] == pytest.approx(0.0)
    c, _ = lc.update(None, np.array([0.0, 0.0, 0.1]), v, odo)          # new lane found
    assert lc.state == "IDLE" and c[2] == pytest.approx(0.1)


def test_hold_keeps_remembered_road_heading():
    jn = J.Junction(); road = np.array([0.0, 0.0, 0.0])
    for k in range(40):                                                 # 20 m of good lane, bus on the road heading 0
        assert jn.update(dict(kind="left", d_m=80.0 - 0.5 * k) if k > 100 else None, road, 1.0, 0.0, 0.5 * k) == (None, None)
    psi_bus = math.radians(8.0)                                         # the bus has turned 8 deg off the road
    k_, _ = jn.update(dict(kind="left", d_m=35.0), None, 0.0, psi_bus, 20.5)   # lane lost 35 m before the turn -> HOLD
    assert jn.state == "HOLD" and jn.psi_tgt == pytest.approx(0.0, abs=1e-6)
    assert k_ == pytest.approx(-J.K_PSI * psi_bus)                      # steers back to the road, not 0


def test_fit_bending_off_the_road_near_a_turn_is_not_valid():
    jn = J.Junction(); road = np.array([0.0, 0.0, 0.0])
    for k in range(40):
        jn.update(None, road, 1.0, 0.0, 0.5 * k)
    arrow = np.array([0.0, math.tan(math.radians(10.0)), -0.8])         # valid by offset/slope, 10 deg off the road
    assert J.lane_valid(arrow, 1.0)
    jn.update(dict(kind="left", d_m=30.0), arrow, 1.0, 0.0, 20.5)
    assert jn.state == "HOLD"
    jn2 = J.Junction()
    for k in range(40):
        jn2.update(None, road, 1.0, 0.0, 0.5 * k)
    jn2.update(dict(kind="left", d_m=60.0), arrow, 1.0, 0.0, 20.5)       # far from the turn: unchanged behaviour
    assert jn2.state == "LANE"


def test_tl_ff_min_v_releases_the_stop_hold(monkeypatch):
    from road_vision.control import planner as P
    monkeypatch.setattr(P, "detect_tl", lambda img, y_h: dict(color="yellow", box=(91, 111, 14, 25), Z=11.8))
    monkeypatch.setattr(P, "detect_stop_line", lambda img, lc, y_h: None)
    img = np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8)
    res = {}
    for opt in (None, 0.5):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, tl_ff_min_v=opt)
        ctl = P.Controller(10.0)
        from collections import deque
        ctl.tl = dict(hist=deque(["yellow"] * ctl.TL_N, maxlen=ctl.TL_N), lost=0, col="yellow", d=1.5, meas=True, go=False)
        res[opt] = ctl._tl_logic(img, 0.01, C.DT, None, C.CY)
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    assert res[None][1] is not None and res[None][1] <= 0.0             # -0.0: wins over the PID -> held at v 0 (R14)
    assert res[0.5][1] is None and res[0.5][0] > 0.5                    # profile only: v_tgt > 0 creeps to the line


def test_ped_behind_gate():
    from road_vision.control.planner import Controller
    class T:
        Y, dY, Z, misses = -4.05, 2.24, -4.9, 0
    out = {}
    for opt in (False, True):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, ped_behind_gate=opt)
        out[opt] = Controller(10.0)._ped_conflict(T(), 8.0)[0]
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    assert out[False] is True and out[True] is False


def test_carla_opts_r14_6_and_route_rows():
    from eval import carla_run as R
    assert K.CARLA_OPTS["lane_change"] and K.CARLA_OPTS["ped_behind_gate"] and K.CARLA_OPTS["tl_ff_min_v"] == 0.5
    for k in ("lane_change", "ped_behind_gate", "tl_ff_min_v"):
        assert not C.OPTS_DEFAULT.get(k)                                # sim defaults unchanged
    for f in (R.route_ppt, R.route_ppt_noridge, R.route9):
        assert f()["opts"]["tlight"] is False
