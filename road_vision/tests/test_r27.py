"""R27 fs_lane: consecutive-frame firing at a lower threshold, recovery on arcs right of the yellow line and near the
odometry-carried anchor, cap 3 m/s, no guard stop. CARLA_OPTS A/B, default off."""
import math
import types
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception import freespace as FS

ROAD = np.full((360, 640, 3), 128, np.uint8)
WALL = np.full((360, 640, 3), 230, np.uint8)


@pytest.fixture
def opts():
    saved = dict(C.OPTS)
    C.OPTS.update(freespace_guard=True, fs_lane=True)
    yield C.OPTS
    C.OPTS.clear(); C.OPTS.update(saved)


def ctl(state="LANE"):
    from road_vision.control.planner import Controller
    p = Controller.__new__(Controller); p.dbg_r25 = {}; p.t_run = 0.0; p.odo = 0.0; p.jpsi = 0.0
    p.jn = types.SimpleNamespace(state=state)
    return p


def test_defaults_off():
    assert not C.OPTS_DEFAULT["fs_lane"] and not K.CARLA_OPTS.get("fs_lane", False)
    assert C.OPTS_DEFAULT["fs_lane_fb"] == "anchor"


def test_consec_needs_three_frames_and_ignores_corner_exit_values():
    from road_vision.control.planner import FS_LANE_TH
    g = FS.Consec(3)
    lab = lambda f: 0.0 if f < FS_LANE_TH else (1.0 if f >= FS_LANE_TH + 0.1 else 0.5)
    assert not any(g.step(lab(f)) for f in [0.22, 0.25, 0.22, 0.31, 0.22, 0.184, 0.24, 0.22])   # R26 t 35-36 values
    assert [g.step(lab(f)) for f in (0.1, 0.0, 0.15)] == [False, False, True]
    assert g.step(lab(0.25)) and not all(g.step(lab(0.9)) for _ in range(3))


def test_anchor_geometry():
    a = FS.Anchor(); a.set(0.0, 0.0, 0.0, 0.5, 0.0, 0.0)          # camera 0.5 m left of the lane centre
    assert a.offset(10.0, 0.0, 0.0)[0] == pytest.approx(0.5)
    assert a.offset(10.0, 2.0, 0.0)[0] == pytest.approx(2.5)        # drifted 2 m left
    e, d = a.offset(10.0, 2.0, 0.0)
    assert a.line_y(e, d, 8.0) == pytest.approx(-2.5) and a.pursuit_kappa(e, d, 8.0) < 0   # steer back right


def test_lane_arcs_respect_yellow_and_anchor(monkeypatch):
    m = FS.road_mask(ROAD)
    k, _ = FS.lane_arcs(m, 0.0)
    assert abs(k) < 1e-9                                           # all road: nearest arc to the current one
    yl = dict(y8=2.0, slope=0.0)                                   # yellow 2 m left: body edge 1.2 m -> arc <= 0.8 m left
    monkeypatch.setattr(FS, "corridor", lambda m_, k_: 0.5 + k_)    # more road to the left
    k, _ = FS.lane_arcs(m, 0.0, yl)
    assert k * 12 ** 2 / 2 + 1.2 <= 2.0 + 1e-9 and k > 0
    k2, _ = FS.lane_arcs(m, 0.0, None, lambda X: 0.0, band=0.5)
    assert k2 * 12 ** 2 / 2 <= 0.5 + 1e-9
    k3, _ = FS.lane_arcs(m, 0.0, dict(y8=0.5, slope=0.0))          # yellow 0.5 m left: only right-bending arcs
    assert k3 < 0 and all(k3 * X * X / 2 + 1.2 <= 0.5 + 1e-9 for X in np.linspace(5, 12, 8))
    assert FS.lane_arcs(m, 0.0, dict(y8=-3.0, slope=0.0)) is None   # yellow far right of the body: nothing qualifies


def test_fs_lane_never_stops_and_caps_3(opts):
    from road_vision.control.planner import FS_LANE_V, FS_REC_V
    p = ctl()
    im = WALL.copy(); im[:, :250] = 128
    caps = []
    for _ in range(4):
        p.t_run += 0.05
        caps.append(p._freespace(im, 0.0, 5.0, 0.05)[1])
    assert caps[:2] == [None, None] and caps[3] in (FS_LANE_V, FS_REC_V)
    for _ in range(20):
        p.t_run += 0.05
        st, cap = p._freespace(WALL, 0.0, 2.0, 0.05)
        assert cap is not None and cap > 0.0                      # no road anywhere: anchor / straight at 1.5, not 0
    assert cap == FS_REC_V


def test_anchor_set_from_good_est_and_dropped_in_turn(opts):
    p = ctl()
    c = np.array([0.0, 0.0, -0.4])                                 # est = +0.4
    p.t_run += 0.05; p._freespace(ROAD, 0.0, 5.0, 0.05, c, 1.0)
    assert p._anchor.p0 is not None and p.dbg_r25["fs_anc"] == pytest.approx(0.4, abs=0.05)
    p.jn.state = "TURN"; p.t_run += 0.05; p._freespace(ROAD, 0.0, 5.0, 0.05, c, 1.0)
    assert p._anchor.p0 is None


def test_dump_fields():
    from eval import carla_dump
    for k in ("fs_anc", "fs_anc_age", "fs_yel", "fs_mode"):
        assert k in carla_dump.FIELDS
