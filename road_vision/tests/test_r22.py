"""R22: chained turns as one odometry-frame path, odometry yaw gain, lane_asphalt only on a plain road with a curb.
Offline / kinematic replay only (CARLA 미검증)."""
import glob
import math
import os
import cv2
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception import lane as LN
from eval import route9_replay as R, carla_route as CR
from carla_bridge import adapter as A

DATA = os.path.join(os.path.dirname(__file__), "data")


def test_opts():
    assert not C.OPTS_DEFAULT["chain_path"] and C.OPTS_DEFAULT["odo_yaw_gain"] == 1.0
    assert K.CARLA_OPTS["chain_path"] and not K.CARLA_OPTS["lane_asphalt"] 
    assert 0.93 <= K.CARLA_OPTS["odo_yaw_gain"] <= 0.96          # 1 / 1.057 (CARLA jpsi over-read at full lock)


def _route9():
    pts, _, _ = CR.load_ppt(CR.ROUTE9_PATH)
    rp, n = CR.loop_points(pts, 1, 53.0)
    route = A.RouteFrame(rp)
    return float(route.s[n]), CR.route_turns(route)


def test_chained_left_right_on_overreading_plant():
    """route9 left (221 m) then right 16 m later (CARLA R17-R22 t 104-118: the right hint cut the left at 80 % yaw).
    Plant turns 1/1.055 of the bicycle model (CARLA over-read); the planner scales its odometry yaw the same."""
    s0, T = _route9()
    g = 1 / 1.055
    start, stop = max(T[2][0] - 80, T[1][1] + 3) - s0, T[3][1] + 40 - s0
    kw = dict(cam_fwd=7.751, start_m=start, stop_m=stop, v0=R.V_CRUISE, yaw_true=g)
    old = R.run("ideal", True, **kw)
    assert old["off_at_s"] is not None                           # R21 TURN: off in the right turn
    tr = []
    new = R.run("ideal", True, trace=tr, chain_path=True, yaw_gain=g, **kw)
    assert new["off_at_s"] is None and new["turns"][3]["max_in"] < 2.0
    te2 = T[2][1] - s0
    head = [t[2] for t in tr if abs(t[0] - te2) <= 0.5]
    assert head and abs(head[0]) <= 5.0                          # heading at the end of the left within 5 deg of the road
    turn = [t[3] for t in tr if T[2][0] - s0 <= t[0] <= T[3][1] - s0]
    assert set(turn) == {"TURN"}                                 # one TURN through both arcs


def test_asphalt_off_without_curb_evidence():
    """R22b ppt t12-14 junction mouth: asphalt edges at the BEV border (no curb 1-4 m right) -> the gate is a no-op."""
    try:
        for name in sorted(glob.glob(os.path.join(DATA, "r22b", "raw_*.jpg"))):
            im = cv2.imread(name)
            out = []
            for asp in (False, True):
                C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, lane_asphalt=asp, lane_band=True, lane_ridge=True)
                L = LN.LaneDetector()
                c, conf, _ = L.detect(im)
                out.append((None if c is None else tuple(c), conf))
                assert getattr(L, "y_r", None) is None
            assert out[0] == out[1], name
    finally:
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)


def test_asphalt_off_when_planner_says_junction():
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, lane_asphalt=True, lane_band=True, lane_ridge=True)
    try:
        im = cv2.imread(os.path.join(DATA, "r20", "raw_073.75.jpg"))
        L = LN.LaneDetector(); L.detect(im)
        assert L.y_r is not None                                 # R20 curve: curb 1.8-2.7 m right -> gate on
        L = LN.LaneDetector(); L.asphalt_ok = False; L.detect(im)
        assert L.y_r is None
    finally:
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
