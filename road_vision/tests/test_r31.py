"""R31 lf_r31 (replaces R30 lf_r30): association rejects only, W freeze, TURN/no-gate reset, edge outvotes a locked est,
filter steers/caps only in LANE/REACQ, steer-back column (CARLA_OPTS A/B, default off). Offline / CARLA 미검증."""
import types
import numpy as np
import pytest
from road_vision import config as C
from road_vision.perception import latfilter as LF


def test_defaults_off():
    from carla_bridge import config as K
    assert C.OPTS_DEFAULT["lf_r31"] is False and not K.CARLA_OPTS.get("lf_r31", False)
    assert "lf_r30" not in C.OPTS_DEFAULT and LF.LatFilter().r31 is False


def test_assoc_codes():
    assert LF.assoc(0.1, 5.15, 5.25) == (0.1, 1)
    assert LF.assoc(0.0, 1.75, 5.25)[1] == 2
    assert LF.assoc(0.0, 3.5, 5.25) == (None, 4)
    assert LF.assoc(0.0, 5.25, 5.25, pair_w=5.0) == (None, 5)


def test_misfit_is_rejected_not_shifted():
    f = LF.LatFilter(r31=True)
    for _ in range(40):
        e, *_ = f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, 5.25)
    e, *_ = f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, 1.75)   # would have been +3.5 in R30
    assert f.code == 2 and not f.acc & 1 and abs(e) < 0.3


def test_w_frozen_outside_clean_lane():
    f = LF.LatFilter(w0=3.0, r31=True)
    for _ in range(100):
        f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, 3.0, None)
    w, pww = f.x[2], f.P[2][2]
    for _ in range(100):
        f.step(5.0, 0.0, 0.05, "REACQ", None, 0.0, 4.5, None)
    assert f.x[2] == pytest.approx(w, abs=1e-9) and f.P[2][2] >= pww and f.x[0] > 0.5


def test_turn_no_output_and_reset_without_yellow():
    f = LF.LatFilter(r31=True)
    for _ in range(40):
        f.step(5.0, 0.0, 0.05, "LANE", 0.2, 1.0, None, None)
    for _ in range(20):
        assert f.step(5.0, 0.02, 0.05, "TURN", 2.0, 1.0, None, None)[0] is None
    e, sd, *_ = f.step(5.0, 0.0, 0.05, "REACQ", -0.8, 0.6, None, None)   # no yellow in view: reset anyway (R30 waited)
    assert e == pytest.approx(-0.8, abs=0.05)


def test_edge_outvotes_a_locked_est():
    def run(edge_e):
        f = LF.LatFilter(w0=3.0, r31=True, edge_e=edge_e)
        for _ in range(200):
            f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, 3.0, None)         # W learned 3.0
        for _ in range(200):                                           # bus 2.5 m right, fit locked on the next line
            e, *_ = f.step(5.0, 0.0, 0.05, "LANE", 0.3, 0.6, 0.5, None)   # (conf < 0.9: not clean), d_R says -2.5
        return e
    assert run(True) < run(False) - 0.5


def _ctl():
    from road_vision.control import planner as P
    p = P.Controller.__new__(P.Controller); p.dbg_r25 = {}; p.t_run = 0.0; p.steer_prev = 0.0; p.jpsi = 0.0
    p._lr = None
    p._yolop = types.SimpleNamespace(step=lambda img, t: None, step_peek=lambda t: None)
    p.lane = types.SimpleNamespace(pair_w=3.5)
    return P, p


def test_planner_lane_only_steering_and_cap():
    saved = dict(C.OPTS)
    try:
        C.OPTS.update(lat_filter=True, lf_r31=True)
        P, p = _ctl()
        img = np.full((360, 640, 3), 128, np.uint8)
        c, st, cap = p._lat_filter(img, np.array([0.0, 0.0, -0.4]), 1.0, 5.0, 0.05, "LANE")
        assert c[-1] == pytest.approx(-0.4, abs=0.05) and st is None and p.dbg_r25["lf_sb"] == pytest.approx(0.0, abs=0.05)
        p._lf.P[0][0] = 1.6 ** 2; p._lf.x[0] = 1.5
        p.t_run += 0.05
        c, st, cap = p._lat_filter(img, np.array([0.0, 0.0, 0.0]), 0.0, 5.0, 0.05, "LANE")
        assert st is None and c[-1] == pytest.approx(-1.5, abs=0.2) and cap <= P.LF30_MID_V
        assert p.dbg_r25["lf_sb"] == pytest.approx(1.5, abs=0.2)
        p.t_run += 0.05
        c0 = np.array([0.0, 0.0, -0.4])
        c, st, cap = p._lat_filter(img, c0, 1.0, 5.0, 0.05, "HOLD")    # HOLD: no steer, no cap from the filter
        assert st is None and cap is None and c is c0 and p.dbg_r25["lf_sb"] is None
        for k in ("lf_nis_e", "lf_assoc", "lf_yoff", "lf_pw", "lf_wchk", "lf_yside"):
            assert k in p.dbg_r25
    finally:
        C.OPTS.clear(); C.OPTS.update(saved)


def test_dump_fields():
    from eval import carla_dump
    for k in ("est_fit", "lf_nis_e", "lf_assoc", "lf_sb"):
        assert k in carla_dump.FIELDS
