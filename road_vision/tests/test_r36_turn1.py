"""R36 item 4: turn1_L root cause (own lane-change yaw/shift read as a junction) -> nh_lc_comp lane-frame cue."""
import math, os
import numpy as np
import pytest
from road_vision import config as C
from road_vision.perception import junction_detect as JD
from road_vision.nav import commands as NQ
from road_vision.control.lane_change import LaneChange

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G2 = os.path.join(ROOT, "reports", "carla_laptop", "r35", "data", "g2")


def test_opt_default_off_and_constants():
    assert C.OPTS_DEFAULT["nh_lc_comp"] is False
    assert NQ.D_TURN == 18.0 and NQ.D_TURN_COMP == 8.0
    assert NQ.CommandQueue(dict(legs=[], stops=[])).d_turn == NQ.D_TURN


def _frames(n_quiet=60, n_shift=40, yaw_deg=16.0, conf_drop=True):
    """quiet lane (d_R 5 m), then the bus's own left lane change: heading ramps to yaw_deg, d_R(10) rises by 10 tan(yaw)."""
    out = []
    for i in range(n_quiet):
        out.append(dict(lc="IDLE", off=0.0, psi=0.0, d10=5.0, conf=1.0))
    for i in range(n_shift):
        f = (i + 1) / n_shift
        psi = math.radians(yaw_deg) * math.sin(math.pi * f)
        off = 3.5 * 0.5 * (1 - math.cos(math.pi * f))
        d10 = min(8.0, 5.0 + 10.0 * math.tan(psi) + off * 0.2)
        out.append(dict(lc="SHIFT", off=off, psi=psi, d10=d10, conf=0.4 if (conf_drop and i % 3 == 0) else 1.0))
    return out


def _run(frames, comp):
    jd, cc, rises = JD.JunctionDetector(), JD.LcComp(), 0
    for fr in frames:
        c = cc.step(fr["lc"], fr["off"], fr["psi"], "LANE") if comp else None
        on, r = jd.step(5.0, fr["d10"], fr["conf"], c)
        rises += r
    return rises


def test_own_lane_change_yaw_makes_a_false_rise_without_comp_only():
    fr = _frames()
    assert _run(fr, comp=False) == 1                                # R35: the yaw alone opens the 'right edge'
    assert _run(fr, comp=True) == 0                                 # R36: lane-frame cue


def test_real_junction_still_rises_with_comp():
    fr = _frames(n_shift=0) + [dict(lc="IDLE", off=0.0, psi=0.0, d10=7.5, conf=0.3)] * 30
    assert _run(fr, comp=True) == 1


def test_lcomp_holds_the_lane_offset_until_the_turn_ends():
    c = JD.LcComp()
    assert c.step("SHIFT", 1.0, 0.1, "LANE") == dict(dpsi=0.0, lat=1.0, active=True)
    o = c.step("SHIFT", 2.0, 0.25, "LANE")
    assert o["lat"] == 2.0 and o["dpsi"] == pytest.approx(0.15)
    c.step("SETTLE", 3.5, 0.2, "LANE")
    o = c.step("IDLE", 0.0, 0.2, "LANE")
    assert o == dict(dpsi=0.0, lat=3.5, active=False)               # in the new lane: right edge 3.5 m further
    c.step("IDLE", 0.0, 0.2, "TURN")
    assert c.step("IDLE", 0.0, 1.7, "REACQ")["lat"] == 0.0          # after the turn: a new road
    jd = JD.JunctionDetector()
    jd.step(5.0, 8.0, 1.0, dict(dpsi=0.0, lat=3.5, active=False))
    assert jd.d10c == pytest.approx(4.5)


def test_lane_change_shift_profile():
    lc = LaneChange()
    assert lc.shift(0.0) == 0.0
    lc.update(dict(kind="left", d_m=0.0), np.array([0.0, 0.0, 0.0]), 4.0, 10.0)
    assert lc.state == "SHIFT"
    assert lc.shift(10.0) == pytest.approx(0.0) and lc.shift(10.0 + lc.ls / 2) == pytest.approx(C.LANE_W / 2)
    assert lc.shift(10.0 + lc.ls) == pytest.approx(C.LANE_W)


def test_queue_uses_d_turn_comp():
    lab = dict(legs=[dict(junctions=[dict(cmd="L", s_in_m=115.0, s_out_m=165.0)], lane_changes=[])], stops=[])
    q = NQ.CommandQueue(lab); q.d_turn = NQ.D_TURN_COMP; q.anchor(100.0, 0.0, leg=0)
    t, _, dbg = q.step(17.0, True, True)
    assert dbg["nh_ev"] == "take" and t["d_m"] == pytest.approx(8.0)


def test_planner_hook_passes_comp(monkeypatch):
    from road_vision.control import planner as P
    seen = []

    class FakeJD:
        d10c = 4.2
        def step(self, v, d10, conf, comp=None):
            seen.append(comp); return False, False
    ctl = object.__new__(P.Controller); ctl.dbg_r25 = {}; ctl._jd = FakeJD(); ctl.odo = 5.0; ctl.jpsi = 0.2
    lc = LaneChange(); lc.state, lc.sgn, lc.odo0, lc.ls = "SHIFT", 1.0, 0.0, 10.0
    ctl.lc = lc
    monkeypatch.setitem(C.OPTS, "nh_lc_comp", False)
    ctl._vision_hint(5.0, {"fs_dr10": 7.0}, 1.0)
    assert seen[-1] is None
    monkeypatch.setitem(C.OPTS, "nh_lc_comp", True)
    ctl._vision_hint(5.0, {"fs_dr10": 7.0}, 1.0)
    assert seen[-1]["active"] and seen[-1]["lat"] == pytest.approx(C.LANE_W / 2) and ctl.dbg_r25["nh_d10c"] == 4.2


@pytest.mark.skipif(not os.path.isdir(G2), reason="R35 g2 frames not in this checkout (reports/carla_laptop/r35 is local)")
def test_g2_replay_evidence():
    from eval import r36_turn1_replay as T
    s = T.main([G2])["summary"]
    assert s["replay_matches_log"] and s["r35_early_takes"] == 16 and s["r35_early_during_own_lane_change"] == 16
    assert s["r36_takes_before_s_in_minus_8"] == 0
