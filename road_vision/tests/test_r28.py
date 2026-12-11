"""R28-prep lat_ref='curb' (A/B, default off): right road boundary d_R(10) - W replaces a steady-wrong est."""
import types
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception.curbref import CurbRef


def test_defaults_off():
    assert C.OPTS_DEFAULT["lat_ref"] == "lane" and K.CARLA_OPTS.get("lat_ref", "lane") == "lane"
    assert C.OPTS_DEFAULT["lat_ref_n"] == 5


def test_switches_after_n_disagreeing_frames_and_back():
    c = CurbRef(n=5)
    outs = [c.step("LANE", 0.0, 1.0, 3.01 + 2.0, None, None) for _ in range(5)]   # e_curb +2.0 vs est 0
    assert [o[1] for o in outs] == [False] * 4 + [True] and outs[-1][0] == pytest.approx(2.0)
    outs = [c.step("LANE", 1.8, 1.0, 3.01 + 2.0, None, None) for _ in range(5)]   # agree again (< 1.0 m)
    assert outs[-1][1] is False and outs[-1][0] == pytest.approx(1.8)


def test_off_at_junctions_turn_wide_and_missing():
    for args in (("TURN", 0.0, 1.0, 5.0, None, None), ("HOLD", 0.0, 1.0, 5.0, None, None),
                 ("LANE", 0.0, 1.0, 5.0, 30.0, None),            # turn hint 30 m ahead
                 ("LANE", 0.0, 1.0, None, None, None),           # no d_R
                 ("LANE", 0.0, 1.0, 3.01 + 2.5, None, None)):    # d_R > W + 2 (junction mouth / wide road)
        c = CurbRef(n=1)
        ref, on, _ = c.step(*args)
        assert not on and ref == 0.0, args


def test_yellow_agreeing_with_est_vetoes():
    c = CurbRef(n=1)
    ref, on, _ = c.step("LANE", 0.0, 1.0, 3.01 + 2.0, None, 5.25)      # yellow says est (0) is right
    assert not on
    ref, on, _ = c.step("LANE", 0.0, 1.0, 3.01 + 2.0, None, 3.25)      # yellow says +2: agrees with the curb
    assert on and ref == pytest.approx(2.0)


def test_w_learned_gt_free_on_good_frames_only():
    c = CurbRef(n=5)
    for _ in range(60):
        c.step("LANE", 0.2, 1.0, 2.7, None, None)                      # d_R - est = 2.5
    for _ in range(100):
        c.step("LANE", 0.9, 1.0, 2.0, None, None)                      # |est| > 0.4: not used
        c.step("LANE", 0.0, 0.5, 2.0, None, None)                      # low conf: not used
    assert c.W == pytest.approx(2.5)


def test_planner_shifts_fit_offset_only_when_on(monkeypatch):
    from road_vision.control.planner import Controller
    from road_vision.perception import freespace as FS, centerline
    saved = dict(C.OPTS); C.OPTS.update(lat_ref="curb")
    try:
        p = Controller.__new__(Controller); p.dbg_r25 = {}; p.t_run = 0.0
        p.jn = types.SimpleNamespace(state="LANE")
        p._yolop = types.SimpleNamespace(step=lambda img, t: np.ones((360, 640), bool), step_peek=lambda t: None)
        monkeypatch.setattr(FS, "d_right", lambda *a, **k: 3.01 + 2.0)
        monkeypatch.setattr(centerline, "yellow_line", lambda img: None)
        fit = np.array([0.001, 0.02, 0.0])                             # est 0, shape kept
        out = [p._lat_ref(None, fit, 1.0) for _ in range(5)]
        assert out[0] is fit and out[-1][2] == pytest.approx(-2.0) and out[-1][:2].tolist() == fit[:2].tolist()
        assert p.dbg_r25["lr_on"] == 1
    finally:
        C.OPTS.clear(); C.OPTS.update(saved)


def test_w_clamped_to_2p5_3p5():
    c = CurbRef(n=5)
    for _ in range(60):
        c.step("LANE", 0.0, 1.0, 1.85, None, None)                     # fsy2-like learning: 1.85 -> clamp 2.5
    assert c.W == pytest.approx(2.5)


def test_yellow_right_of_bus_ignored():
    from road_vision.control.planner import yellow_left
    assert yellow_left(dict(y8=-4.5, slope=0.0)) is None               # R27 plaza grass
    assert yellow_left(dict(y8=4.4, slope=0.0))["y8"] == 4.4


def test_curb_arcs_pick_arc_w_from_curb():
    from road_vision.perception import freespace as FS
    road = np.zeros((360, 640), bool)
    from road_vision.perception import distance as D
    vv, uu = np.mgrid[0:360, 0:640]
    ok = vv > D.ground_to_pixel(np.array([40.0]), np.array([0.0]))[1][0]
    X = np.where(ok, 1.0, 0.0)                                         # build a road band bending left: Y in [k X^2/2 - 1.75, +5]
    k_true = 0.04
    for x in np.linspace(4, 16, 120):
        for yy in np.linspace(-1.5, 5.0, 60):
            u, v = D.ground_to_pixel(np.array([x]), np.array([k_true * x * x / 2 + yy]))
            u, v = int(round(u[0])), int(round(v[0]))
            if 0 <= u < 640 and 0 <= v < 360:
                road[max(v - 1, 0):v + 2, max(u - 2, 0):u + 3] = True
    k, f = FS.curb_arcs(road, road, 0.0, None, 1.5)
    assert abs(k - k_true) <= 0.02 and f > 0.5


def test_post_stop_cap_holds_for_post_stop_m_of_travel():
    from road_vision import config as C
    from road_vision.control.planner import Controller, PS_V
    def run(m=None):
        saved = dict(C.OPTS)
        try:
            if m is not None:
                C.OPTS["post_stop_m"] = m
            p = Controller.__new__(Controller); p.dbg_r25 = {}
            assert p._post_stop(5.0, 0.05) is None                     # never stopped: no cap
            for _ in range(25):
                assert p._post_stop(0.0, 0.05) in (None, PS_V)
            p._lr = dict(t=0.0, ec=0.0, est=0.0)                       # perception agreement no longer releases it
            n = 0
            while p._post_stop(5.0, 0.05) == PS_V:
                n += 1
            return n * 5.0 * 0.05
        finally:
            C.OPTS.clear(); C.OPTS.update(saved)
    assert C.OPTS_DEFAULT["post_stop_m"] == 30.0
    assert abs(run() - 30.0) <= 0.3 and abs(run(12.0) - 12.0) <= 0.3


def test_fs_lane_recovery_uses_curb_when_lat_ref_valid():
    import types
    from road_vision import config as C
    from road_vision.perception import freespace as FS
    from road_vision.control.planner import Controller, FS_LANE_V, FS_REC_V
    saved = dict(C.OPTS)
    try:
        C.OPTS.update(freespace_guard=True, fs_lane=True)
        p = Controller.__new__(Controller); p.dbg_r25 = {}; p.t_run = 0.0; p.odo = 0.0; p.jpsi = 0.0
        p.jn = types.SimpleNamespace(state="LANE")
        wall = np.full((360, 640, 3), 230, np.uint8); wall[:, :250] = 128
        road = np.ones((360, 640), bool)
        for i in range(6):
            p.t_run += 0.05
            p._lr = dict(t=p.t_run, ec=0.3, est=3.0, mask=road, W=3.0)
            st, cap = p._freespace(wall, 0.0, 5.0, 0.05)
        assert p.dbg_r25["fs_mode"] == 5 and cap == FS_LANE_V
        p.t_run += 0.05                                                # stale lat_ref: no curb target
        st, cap = p._freespace(wall, 0.0, 5.0, 0.05)
        assert p.dbg_r25["fs_mode"] in (4, 6) and cap == FS_REC_V
    finally:
        C.OPTS.clear(); C.OPTS.update(saved)


def test_r28_defaults_and_dump_fields():
    from road_vision import config as C
    from eval import carla_dump
    assert C.OPTS_DEFAULT["post_stop_cap"] is False and C.OPTS_DEFAULT["post_stop_m"] == 30.0 and C.OPTS_DEFAULT["lat_ref"] == "lane"
    for k in ("fs_dr10c", "ps_on", "ps_dist", "lr_on", "lr_ec"):
        assert k in carla_dump.FIELDS
