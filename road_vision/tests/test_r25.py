"""R25: est-independent road check (freespace_guard, CARLA A/B), async UFLD veto counters. Offline (CARLA 미검증)."""
import os
import cv2
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception import freespace as FS

DATA = os.path.join(os.path.dirname(__file__), "data")


def test_opts_ab_only():
    assert not C.OPTS_DEFAULT["freespace_guard"] and not K.CARLA_OPTS.get("freespace_guard", False)


def test_corridor_not_road_on_sidewalk_and_flowerbed():
    """R24 base ppt1 t74 (bus on the sidewalk, GT cam -2.7 m, est +2.67 conf 1) and veto r9_1 t136 (stopped facing the
    flowerbed): corridor asphalt < 0.30. R20 t73.75 (in lane): > 0.6."""
    for name, lo in (("r25/b1_074.00.jpg", True), ("r25/v1_136.00.jpg", True), ("r20/raw_073.75.jpg", False)):
        f = FS.corridor(FS.road_mask(cv2.imread(os.path.join(DATA, name))), 0.0)
        assert (f < 0.30) if lo else (f > 0.6), (name, f)


def test_distrust_ema_needs_three_frames_and_releases():
    d = FS.Distrust()
    assert [d.step(0.0) for _ in range(3)] == [False, False, True]
    assert d.step(0.9) and not all(d.step(0.9) for _ in range(5))


def test_freespace_overrides_steer_only_in_distrust():
    from road_vision.control.planner import Controller, FS_V
    p = Controller.__new__(Controller); p.dbg_r25 = {}
    side = cv2.imread(os.path.join(DATA, "r25", "b1_074.00.jpg"))
    road = cv2.imread(os.path.join(DATA, "r20", "raw_073.75.jpg"))
    assert p._freespace(road, 0.01) == (0.01, None)
    outs = [p._freespace(side, 0.0) for _ in range(3)]
    assert outs[0][1] is None and outs[2][1] in (0.0, FS_V) and p.dbg_r25["fs_on"] == 1


def test_dump_has_r25_fields():
    from eval import carla_dump
    for k in ("fs_frac", "fs_on", "veto_trig", "veto_used", "veto_agree", "k_odom", "th_lane"):
        assert k in carla_dump.FIELDS
