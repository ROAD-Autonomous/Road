"""R7DL: detection backend switch (blob default, yolo = COCO YOLO11n via ONNX Runtime)."""
import os, sys, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from road_vision import config as C

def test_default_is_blob():
    assert C.OPTS_DEFAULT["det_backend"] == "blob"

def _frame():
    from sim.scenarios import ALL
    from sim.world import Renderer, Bus, EGO_D
    sc = ALL[4](False)
    road = sc["road"]; x, y, p = road.pose(sc["start_s"], EGO_D)
    bus = Bus(x, y, p, sc["v0"], 0)
    rend = Renderer(road, sc["stop_s"], sc["seed"], False, sc["cars"], sc["peds"], sc.get("crosswalk_s"))
    cx, cy, _ = bus.camera()
    return rend.render(bus, road.project(cx, cy, 0)[0], 0.0), sc

def test_yolo_mapping_uses_same_range_formula(monkeypatch):
    from road_vision.perception import dl_detector as D
    yb = int(C.CY + C.F * C.CAM_H / 12.0)               # foot row of a 12 m ground point
    h = int(1.7 * C.F / 12.0); w = h // 3
    x = int(C.CX - w / 2)                               # straight ahead
    monkeypatch.setattr(D, "yolo_raw", lambda img, **kw: [(0, 0.9, (x, yb - h, w, h)), (2, 0.9, (x - 40, yb - 60, 80, 60))])
    center = np.array([0.0, 0.0, 0.0])
    v, peds, occ = D.detect_all(np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8), center, C.CY, None)
    assert len(peds) == 1 and abs(peds[0]["Z"] - C.F * C.CAM_H / (yb - C.CY)) < 1e-9 and abs(peds[0]["Y"]) < 0.2
    assert len(v) == 1 and v[0]["Z_ground"] == C.F * C.CAM_H / (yb - C.CY) and not v[0]["clipped"] and occ == []

def test_switch_routes_detection(monkeypatch):
    from road_vision.control import planner
    from road_vision.perception import dl_detector as D
    from eval.evaluator import nav_distances
    img, sc = _frame()
    calls = {"yolo": 0, "blob": 0}
    real_all, real_v = D.detect_all, planner.detect_vehicles
    monkeypatch.setattr(D, "detect_all", lambda *a: (calls.__setitem__("yolo", calls["yolo"] + 1), real_all(*a))[1])
    monkeypatch.setattr(planner, "detect_vehicles", lambda *a, **k: (calls.__setitem__("blob", calls["blob"] + 1), real_v(*a, **k))[1])
    for backend in ("blob", "yolo"):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, det_backend=backend)
        ctl = planner.Controller(sc["cruise"], sc["commands"], True, nav_dist=nav_distances(sc))
        for _ in range(3):
            steer, acc = ctl.step(img, sc["v0"])
            assert np.isfinite(steer) and np.isfinite(acc)
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    assert calls == {"yolo": 3, "blob": 3}

def test_yolo_runs_on_real_photo_shape():
    """The ONNX model loads and returns well-formed boxes (empty is allowed on flat-shaded synthetic frames)."""
    from road_vision.perception import dl_detector as D
    img, _ = _frame()
    out = D.yolo_raw(img)
    assert all(k in (0, 2, 5, 7) and 0 <= s <= 1 and len(b) == 4 for k, s, b in out)
