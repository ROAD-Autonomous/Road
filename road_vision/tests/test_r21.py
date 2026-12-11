"""R21: lat_odo_gate must only filter jumps, never fabricate a measurement; --opt key=value CLI.
Tested without CARLA (CARLA 미검증)."""
import argparse
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception import lane as LN, lane_viz as V
from eval.carla_run import parse_opt


def test_parse_opt():
    assert parse_opt("lat_odo_gate=False") == ("lat_odo_gate", False)
    assert parse_opt("lane_asphalt=True") == ("lane_asphalt", True)
    assert parse_opt("tl_noev_s=3") == ("tl_noev_s", 3)
    assert parse_opt("hold_right_m=0.5") == ("hold_right_m", 0.5)
    with pytest.raises(ValueError, match="unknown opt"):
        parse_opt("not_a_real_opt=1")
    p = argparse.ArgumentParser()
    p.add_argument("--opt", action="append", default=[], type=lambda s: parse_opt(s))
    a = p.parse_args(["--opt", "lat_odo_gate=False", "--opt", "lane_asphalt=True"])
    assert dict(a.opt) == dict(lat_odo_gate=False, lane_asphalt=True)


def test_gate_never_fabricates_and_conf0_survives():
    g = LN.LatOdoGate()
    g.center = np.array([0.0, 0.0, 0.35])
    c, conf = g.step(None, 0.0, 7.0, 0.06, 0.05)
    assert c is None and conf == 0.0                          # no measurement: pass through, no conf 0.5
    # a jumped measurement is rejected as conf 0, not replaced by a prediction
    g = LN.LatOdoGate()
    g.center = np.array([0.0, 0.0, 0.35])
    c, conf = g.step(np.array([0.0, 0.0, -3.41]), 1.0, 7.0, 0.06, 0.05)
    assert c is None and conf == 0.0 and g.held > 0


def test_gate_time_limit_expires_at_standstill():
    g = LN.LatOdoGate()
    g.center = np.array([0.0, 0.0, 0.35])
    for i in range(9):                                        # 0.45 s at v = 0: 15 m never elapses; fits disagree so no 5-frame relock
        c, conf = g.step(np.array([0.0, 0.0, -3.41 - 0.5 * i]), 1.0, 0.0, 0.0, 0.05)
        assert c is None and conf == 0.0, (i, c, conf, g.held_t)
    c, conf = g.step(np.array([0.0, 0.0, -8.0]), 1.0, 0.0, 0.0, 0.05)   # 0.50 s: accept
    assert conf == 1.0 and abs(V.est_lat(c) - 8.0) < 0.01 and g.held_t == 0.0


def test_gate_relock_after_five_consistent_frames():
    g = LN.LatOdoGate()
    g.center = np.array([0.0, 0.0, 0.35])
    new = np.array([0.0, 0.0, -0.02])                         # R21 route9 t 20: GT cam ~0 after a turn
    for i in range(4):
        c, conf = g.step(new, 1.0, 1.4, 0.0, 0.05)
        assert c is None and conf == 0.0 and g.n_ok == i + 1
    c, conf = g.step(new, 1.0, 1.4, 0.0, 0.05)
    assert conf == 1.0 and abs(V.est_lat(c) - 0.02) < 0.01


def test_r9_t19_23_turn_exit_accepts_after_reset():
    """CARLA R21 route9 t 19.5-20: TURN/HOLD exit, est jumped to -3.44 vs GT 0.02 and stayed locked.
    After a junction reset the first LANE measurement must be accepted (gate is off at turn exit)."""
    g = LN.LatOdoGate()
    g.center = np.array([0.0, 0.0, 3.44])                     # stale pre-exit prediction
    g.reset()                                                 # planner: reset on HOLD/TURN/REACQ and at turn exit
    c, conf = g.step(np.array([0.0, 0.0, -0.02]), 1.0, 1.34, 0.0, 0.05)
    assert conf == 1.0 and abs(V.est_lat(c) - 0.02) < 0.01


def test_opts_still_carla_only():
    for k in ("lane_asphalt", "lat_odo_gate"):
        assert not C.OPTS_DEFAULT[k]
