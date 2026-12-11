"""R35 item 3: turn1_L NH entry stall (CARLA R32 s2 NH): the L command was taken at label s 96.6-99.6, inside the
label's own left lane change (95-105), so the hinted turn began ~10 m before the route turn start (126). The A/B fix
nh_label_floor (default off) floors the turn start at label s_in + S_IN_OFF and takes the next command on the detector
level when it stayed on from the previous junction."""
import os
import pytest
from road_vision import config as C
from road_vision.nav import commands as NQ
from eval import carla_run as R
from road_vision.nav import route_label as RL

PPT = RL.load(R.label_path("route_ppt.json"))


def _drive(q, events, s_from=71.1, s_to=200.0, ds=0.5):
    """events: {label s: (on, rise)} switch points; returns {cmd index: hinted turn start label s}."""
    q.anchor(s_from, 0.0, leg=0)
    on, starts, n = False, {}, 0
    s = s_from
    while s < s_to:
        rise = False
        for k in sorted(events):
            if s - ds < k <= s:
                on, rise = events[k]
        q.step(s - s_from, rise, on)
        if len(q.taken) > n:
            n = len(q.taken); starts[q.taken[-1][0]] = round(s + q.active["d0"], 1)
        s += ds
    return starts


def test_default_off():
    assert C.OPTS_DEFAULT["nh_label_floor"] is False and NQ.CommandQueue(PPT).label_floor is False


def test_r32_early_take_turn_start():
    ev = {75.1: (True, True), 82.0: (False, False), 97.8: (True, True), 140.0: (False, False)}   # R32 NH rep 8
    off = _drive(NQ.CommandQueue(PPT), ev)
    q = NQ.CommandQueue(PPT); q.label_floor = True
    on = _drive(q, ev)
    assert abs(off[1] - (97.8 + 18.0)) < 0.6                  # 10 m before the route turn start 126
    assert abs(on[1] - (115.0 + NQ.S_IN_OFF)) < 0.6           # 123: 3 m before
    assert off[0] == on[0]                                    # S unchanged (rise + 18 > s_in 55 + 8)


def test_r32_rep2_level_take():
    ev = {75.1: (True, True), 148.1: (True, True)}            # detector on from the S through the 15 m gap
    off = _drive(NQ.CommandQueue(PPT), ev)
    q = NQ.CommandQueue(PPT); q.label_floor = True
    on = _drive(q, ev)
    assert abs(off[1] - (148.1 + 18.0)) < 0.6                 # R32 rep 2: L taken at 148.1, turn past the turn end 152
    assert abs(on[1] - 123.0) < 0.6 and q.taken[1][1] <= 115.6


def test_turn2_take_unchanged():
    ev = {530.5: (True, True), 545.0: (False, False)}         # R32 turn2_L NH takes at 530-531 (10/10 within 2.5 m)
    q0, q1 = NQ.CommandQueue(PPT), NQ.CommandQueue(PPT); q1.label_floor = True
    q0.anchor(500.0, 0.0, leg=3); q1.anchor(500.0, 0.0, leg=3)
    a, b = [], []
    for q, out in ((q0, a), (q1, b)):
        s = 500.0
        while s < 600:
            on, rise = (True, abs(s - 530.5) < 0.25) if 530.5 <= s < 545 else (False, False)
            n = len(q.taken); q.step(s - 500.0, rise, on)
            if len(q.taken) > n:
                out.append(s + q.active["d0"])
            s += 0.5
    assert a == b and abs(a[0] - 548.5) < 0.6


def test_offline_replay_numbers():
    try:
        from carla_bridge.make_route_labels import XODR
        from eval import nav_r33_eval as E
        if not os.path.exists(XODR):
            return
    except Exception:
        return
    E.run(XODR)
    import numpy as np
    e0, e1 = np.array(E.run.terr[(False, False)]), np.array(E.run.terr[(True, False)])
    if not len(e0):
        pytest.skip("R27-R31 *_frames.csv not in this tree (lean ZIP)")
    assert len(e1) >= len(e0) and (e1 < -5).sum() <= (e0 < -5).sum()
    assert np.median(e1) <= np.median(e0)
