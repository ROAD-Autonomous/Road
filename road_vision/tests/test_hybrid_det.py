"""HYBRID: det_backend yolo11n switch (blob default), YOLO traffic lights, stopgo / lead YOLO opts, det_compare scoring."""
import numpy as np
import pytest
from road_vision import config as C


def test_backend_default_blob_and_opts_off():
    from road_vision.perception import dl_detector as D
    assert C.OPTS_DEFAULT["det_backend"] == "blob" and "yolo11n" in D.BACKENDS
    assert C.OPTS_DEFAULT["stopgo_yolo"] is False and C.OPTS_DEFAULT["lead_yolo_gate"] is False


def test_tl_color_and_detect_tl_yolo(monkeypatch):
    from road_vision.perception import dl_detector as D
    img = np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8)
    img[40:46, 300:306] = (0, 255, 0)                       # bright green lamp (BGR)
    monkeypatch.setattr(D, "yolo_raw", lambda im, **kw: [(D.TRAFFIC_LIGHT, 0.8, (296, 30, 14, 30)), (2, 0.9, (100, 250, 80, 60))])
    D._last.clear()
    t = D.detect_tl_yolo(img)
    assert t["color"] == "green" and t["box"] == (296, 30, 14, 30) and t["Z"] > 0
    assert D.tl_color(np.zeros_like(img), (296, 30, 14, 30)) is None


def test_yolo_cache_is_per_frame(monkeypatch):
    from road_vision.perception import dl_detector as D
    calls = []
    monkeypatch.setattr(D, "yolo_raw", lambda im, **kw: calls.append(1) or [])
    D._last.clear()
    a = np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8)
    D.yolo_raw_cached(a); D.yolo_raw_cached(a)
    a[::17, ::23] = 9                                        # same buffer rewritten in place = a new frame
    D.yolo_raw_cached(a)
    assert len(calls) == 2


def test_unknown_backend_rejected(monkeypatch):
    from road_vision.control.planner import Controller
    monkeypatch.setitem(C.OPTS, "det_backend", "nope")
    with pytest.raises(ValueError):
        Controller(10.0, []).step(np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8), 5.0, 0.05)


def test_lead_yolo_gate(monkeypatch):
    from road_vision.control.planner import Controller
    ctl = Controller(10.0, [])

    class T:
        box, Z = (300, 200, 40, 30), 15.0
    ctl._yolo_dets = ([], [])
    assert ctl._lead_yolo_gate(T(), None, None, C.CY) is None          # no YOLO vehicle -> no lead
    ctl._yolo_dets = ([dict(box=(302, 201, 40, 30), Z_ground=15.0)], [])
    assert ctl._lead_yolo_gate(T(), None, None, C.CY) is not None     # overlapping YOLO box -> lead kept
    ctl._yolo_dets = ([], [])
    assert ctl._lead_yolo_gate(T(), None, None, C.CY) is not None     # matched within the last LEAD_GATE_N frames
    for _ in range(Controller.LEAD_GATE_N):
        ctl._lead_yolo_gate(T(), None, None, C.CY)
    assert ctl._lead_yolo_gate(T(), None, None, C.CY) is None


def test_stopgo_yolo_veto(monkeypatch):
    from road_vision.control.planner import Controller
    monkeypatch.setitem(C.OPTS, "stopgo", True)
    ctl = Controller(10.0, []); ctl.state = "STOPPED"
    ctl._yolo_dets = ([dict(box=(300, 200, 60, 50), Z_ground=7.0, clipped=False)], [])
    for _ in range(100):
        ctl._depart_logic(None, 0.05)
    assert ctl.departed                                       # stopgo_yolo off: the YOLO car is not consulted (no tracker lead)
    monkeypatch.setitem(C.OPTS, "stopgo_yolo", True)
    ctl = Controller(10.0, []); ctl.state = "STOPPED"
    ctl._frame = (None, None, C.CY)
    ctl._yolo_dets = ([dict(box=(300, 200, 60, 50), Z_ground=7.0, clipped=False)], [])
    for _ in range(100):
        ctl._depart_logic(None, 0.05)
    assert not ctl.departed and ctl.stopgo_why[0][0] == "vehicle"
    ctl._yolo_dets = ([], [])
    for _ in range(100):
        ctl._depart_logic(None, 0.05)
    assert ctl.departed


def test_match_pr_bins():
    from eval.det_compare import match_pr
    g = [dict(cls="vehicle", box=(0, 0, 10, 10), Z=5.0), dict(cls="person", box=(50, 50, 5, 10), Z=25.0)]
    d = [dict(cls="vehicle", box=(1, 1, 10, 10), Z=5.5, score=0.9), dict(cls="vehicle", box=(100, 100, 10, 10), Z=15.0, score=0.5)]
    r = match_pr([(d, g)])
    assert r["vehicle"]["0-10"]["tp"] == 1 and r["vehicle"]["10-20"]["fp"] == 1 and r["person"]["20-40"]["fn"] == 1
    assert r["vehicle"]["0-10"]["precision"] == 1.0 and r["person"]["20-40"]["recall"] == 0.0


def test_yolo_occluder_has_side_tracker_keys(monkeypatch):
    from road_vision.perception import dl_detector as D
    monkeypatch.setattr(D, "yolo_raw", lambda im, **kw: [(2, 0.9, (20, 200, 120, 60))])   # car far left, beside the corridor
    D._last.clear()
    _, _, occ = D.detect_all(np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8), np.zeros(3), C.CY, None)
    assert occ and {"Y_out", "W_b", "Y_in"} <= set(occ[0]) and occ[0]["W_b"] > 0
