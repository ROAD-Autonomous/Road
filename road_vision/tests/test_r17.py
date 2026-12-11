"""R17: CARLA R17 laptop failures on 35ea1e0 (route_ppt t 69-82 s curb / planter, route9 t 104-118 s chained turn) -
static-contact scorer, lane-memory jump guard needing a lane-wide pair, junction HOLD right-boundary margin. Tested
without CARLA (CARLA 미검증)."""
import csv
import math
import os
from types import SimpleNamespace
import numpy as np
from road_vision import config as C
from road_vision.control import pure_pursuit as PP, planner as PL
from carla_bridge import adapter as A, config as K

R17 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "carla_laptop", "r17")


def _events(path):
    s, tp = A.StaticContact(), None
    for r in csv.DictReader(open(path)):
        t = float(r["t"])
        s.step(t, float(r["v"]), float(r["brake"]), float(r["throttle"]), 0.05 if tp is None else t - tp,
               accel=float(r["accel"]))
        tp = t
    return s.events


def test_opts_carla_only():
    for k in ("static_contact", "lane_jump_w", "hold_right_m"):
        assert not C.OPTS_DEFAULT[k] and K.CARLA_OPTS[k]


def test_static_contact_on_r17_frames():
    ppt = _events(os.path.join(R17, "ppt", "frames.csv"))
    assert not any(k == "decel" for t, k in ppt)                          # R18: t 71.4 was under a commanded brake 0.24
    assert any(k == "blocked" and 73.0 <= t <= 82.7 for t, k in ppt)      # throttle 1.0 at v 0.04 m/s
    r9 = _events(os.path.join(R17, "r9", "frames.csv"))
    assert any(k == "decel" and 108.5 <= t <= 109.0 for t, k in r9)
    assert any(k == "blocked" and 110.0 <= t <= 118.9 for t, k in r9)


def test_static_contact_ignores_commanded_braking_and_deliberate_stops():
    s, v = A.StaticContact(), 8.6
    for k in range(60):                                                   # -5 m/s^2 ped stop at brake 0.24 (R18: even at 8 m/s^2)
        v = max(v - 8.0 * 0.05, 0.0)
        s.step(k * 0.05, v, 0.242, 0.0, 0.05, accel=-5.0)
    for k in range(60, 160):                                              # stop-hold with throttle (deliberate)
        s.step(k * 0.05, 0.0, 0.0, 0.7, 0.05, deliberate=True)
    assert s.events == []
    s.step(8.05, 0.0, 0.0, 0.7, 0.05)
    assert s.events == []                                                 # blocked needs > 2 s


def _drive(lm, fits, pair_ok):
    for f in fits:
        lm.update(f, 8.0, 0.0, 0.05, pair_ok=pair_ok)
        d = lm.steer(f, 8.0)
    return d


def test_lane_memory_jump_needs_pair_with_gate():
    straight, jumped = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -2.0])   # one-line curb fit 2 m right
    for gate in (False, True):
        lm = PP.LaneMemory(); lm.PAIR_GATE = gate
        _drive(lm, [straight] * 20, True)
        d = _drive(lm, [jumped] * 60, False)                              # 3 s: memory used up after ~1 s
        if gate:
            assert np.allclose(lm.last[0], straight) and abs(d) < 1e-3    # held, no steer toward the curb
        else:
            assert np.allclose(lm.last[0], jumped) and d < -0.01          # R12: accepted after 1.5 s
    lm = PP.LaneMemory(); lm.PAIR_GATE = True
    _drive(lm, [straight] * 20, True)
    _drive(lm, [jumped] * 31, True)                                       # a lane-wide pair is accepted after JUMP_HOLD
    assert np.allclose(lm.last[0], jumped)


def test_hold_right_margin():
    me = lambda f: SimpleNamespace(lane=SimpleNamespace(fits=[None, f]))
    k = PL.Controller._hold_right(me(np.array([0.0, 0.0, -1.5])), 0.5)   # gap 1.5 - 1.25 = 0.25 m < 0.5
    assert math.isclose(k, PL.K_BND * 0.25) and k > 0                    # steer left
    assert PL.Controller._hold_right(me(np.array([0.0, 0.0, -2.0])), 0.5) == 0.0
    assert PL.Controller._hold_right(me(np.array([0.0, 0.0, -0.3])), 0.5) == PL.BND_MAX
    assert PL.Controller._hold_right(me(np.array([0.0, 0.0, 1.0])), 0.5) == 0.0   # a left line
    assert PL.Controller._hold_right(me(None), 0.5) == 0.0
