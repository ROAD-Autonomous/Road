"""R29 lat_filter: always-on lateral Kalman filter (CARLA_OPTS A/B, default off). Offline / CARLA 미검증."""
import math
import types
import numpy as np
import pytest
from road_vision import config as C
from road_vision.perception import latfilter as LF


def test_defaults_off():
    from carla_bridge import config as K
    assert C.OPTS_DEFAULT["lat_filter"] is False and not K.CARLA_OPTS.get("lat_filter", False)


def test_tracks_est_and_rejects_a_jump():
    f = LF.LatFilter()
    for _ in range(40):
        e, sd, psi, W, acc = f.step(5.0, 0.0, 0.05, "LANE", 0.3, 1.0, None, None)
    assert e == pytest.approx(0.3, abs=0.05) and acc & 1
    e, sd, psi, W, acc = f.step(5.0, 0.0, 0.05, "LANE", 3.6, 1.0, None, None)   # R27-style est jump +3.3 m
    assert not acc & 1 and abs(e - 0.3) < 0.2


def test_w_is_a_state_and_relearns_when_the_edge_moves():
    f = LF.LatFilter(w0=3.0)
    for _ in range(200):
        f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, 2.8, None)       # road edge 2.8 m right of the centred bus
    assert f.x[2] == pytest.approx(2.8, abs=0.15)
    for _ in range(400):
        f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, 4.2, None)       # wider block: edge 4.2 m (R28 second mode)
    assert f.x[2] == pytest.approx(4.2, abs=0.25) and abs(f.x[0]) < 0.3
    for _ in range(100):
        f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, 9.0, None)       # bus bay: clamped
    assert f.x[2] <= LF.W_MAX + 1e-9


def test_curb_carries_e_when_the_fit_is_gone():
    f = LF.LatFilter(w0=3.0)
    for _ in range(100):
        f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, 3.0, None)      # W learned 3.0 while the fit is good
    for k in range(60):                                          # no fit (crosswalk / plaza); curb shows a 1.5 m right drift
        e, sd, *_ = f.step(5.0, 0.0, 0.05, "REACQ", None, 0.0, 3.0 - 1.5 * min(1.0, k / 30), None)
    assert e == pytest.approx(-1.5, abs=0.3) and sd < 0.5


def test_runs_in_every_state_and_variance_grows_without_cues():
    f = LF.LatFilter()
    f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)
    sds = []
    for js in ("HOLD", "TURN", "REACQ"):
        for _ in range(40):
            e, sd, *_ = f.step(5.0, 0.01, 0.05, js, None, 0.0, None, None)
        sds.append(sd)
    assert sds[0] < sds[1] < sds[2] and LF.v_cap(sds[-1]) is not None and LF.v_cap(0.2) is None


def test_planner_hold_and_cap(monkeypatch):
    from road_vision.control import planner as P
    saved = dict(C.OPTS)
    try:
        C.OPTS.update(lat_filter=True)
        p = P.Controller.__new__(P.Controller); p.dbg_r25 = {}; p.t_run = 0.0; p.steer_prev = 0.0; p.jpsi = 0.0
        p._lr = None
        p._yolop = types.SimpleNamespace(step=lambda img, t: None, step_peek=lambda t: None)
        img = np.full((360, 640, 3), 128, np.uint8)
        c, st, cap = p._lat_filter(img, np.array([0.0, 0.0, -0.4]), 1.0, 5.0, 0.05, "LANE")
        assert c[-1] == pytest.approx(-0.4, abs=0.05) and st is None and p.dbg_r25["lf_ms"] < 50
        for _ in range(200):                                     # no lane, no curb: lost -> heading hold + crawl
            p.t_run += 0.05; p.jpsi += 0.002
            c, st, cap = p._lat_filter(img, None, 0.0, 5.0, 0.05, "LANE")
        assert st is not None and st < 0 and cap <= P.LF_HOLD_V
        for k in ("lf_e", "lf_sd", "lf_W", "lf_acc", "fs_dr10", "fs_dr10c"):
            assert k in p.dbg_r25
    finally:
        C.OPTS.clear(); C.OPTS.update(saved)


def test_dump_fields():
    from eval import carla_dump
    for k in ("lf_e", "lf_sd", "lf_psi", "lf_W", "lf_acc", "lf_hold", "lf_ms", "fs_dr10", "fs_dr10c"):
        assert k in carla_dump.FIELDS
