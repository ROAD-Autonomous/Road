"""HYBRID2 light_cls (untrained; synthetic end-to-end only), preset hybrid_v1, det_every. No real CARLA (CARLA 미검증)."""
import numpy as np
import pytest
from road_vision import config as C


def test_light_cls_end_to_end_synthetic(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from train.light_cls import data as LD, train as LT
    from road_vision.perception import dl_detector as D, light_cls as LC
    onnx_p, meta = LT.run(LD.synthetic(800, 0), LD.synthetic(200, 1), str(tmp_path / "lc"), epochs=4, source="synthetic:800")
    assert meta["val_acc"] is not None and meta["val_acc"] > 0.9 and "pipeline check" in meta["note"]
    rng = np.random.default_rng(5)
    img = np.full((C.IMG_H, C.IMG_W, 3), 120, np.uint8); boxes = []
    for j, st in enumerate(("red", "green", "yellow")):
        crop, (x, y, w, h) = LD.synth_crop(rng, st)
        x0, y0 = 100 + 150 * j, 10
        img[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        boxes.append((D.TRAFFIC_LIGHT, 0.9, (int(x0 + x), int(y0 + y), int(w), int(h))))
    monkeypatch.setattr(D, "yolo_raw", lambda im, **kw: boxes); D._last.clear()
    monkeypatch.setitem(C.OPTS, "light_cls", True); monkeypatch.setitem(C.OPTS, "light_cls_model", onnx_p)
    LC._sess.clear()
    got = [d["color"] for d in D.tl_boxes(img, y_h=C.IMG_H)]
    assert got == ["red", "green", "yellow"]
    monkeypatch.setitem(C.OPTS, "light_cls_model", str(tmp_path / "missing.onnx")); D._last.clear()
    with pytest.raises(FileNotFoundError):
        D.tl_boxes(img, y_h=C.IMG_H)
    monkeypatch.setitem(C.OPTS, "light_cls", False); D._last.clear()
    assert all(d["p_cls"] is None for d in D.tl_boxes(img, y_h=C.IMG_H))


def test_preset_hybrid_v1_and_defaults():
    from eval import carla_run as R
    assert C.OPTS_DEFAULT["det_backend"] == "blob" and C.OPTS_DEFAULT["det_every"] == 1
    assert C.OPTS_DEFAULT["light_cls"] is False
    assert R.parse_opt("preset=hybrid_v1") == ("preset", "hybrid_v1")
    with pytest.raises(ValueError):
        R.parse_opt("preset=nope")
    got = dict(C.expand_presets([("preset", "hybrid_v1"), ("det_size", "384x640")]))
    assert got == dict(det_backend="yolo11n", det_size="384x640", det_every=2)
    assert dict(C.expand_presets([("preset", "hybrid_v1")]))["det_size"] == "192x320"


def test_det_every_reuses_raw_boxes(monkeypatch):
    from road_vision.control.planner import Controller
    from road_vision.perception import dl_detector as D
    calls = []
    monkeypatch.setattr(D, "yolo_raw", lambda im, **kw: calls.append(1) or [])
    D._last.clear()
    for k, v in dict(det_backend="yolo11n", det_size="192x320", det_every=2).items():
        monkeypatch.setitem(C.OPTS, k, v)
    ctl = Controller(10.0, [])
    rng = np.random.default_rng(0)
    reused = []
    for i in range(6):
        img = rng.integers(0, 255, (C.IMG_H, C.IMG_W, 3), dtype=np.uint8)
        n0 = len(calls)
        D.yolo_raw_cached(img) if i == 0 else None               # first frame: something to re-use
        ctl.step(img, 5.0, 0.05)
        reused.append(ctl.det_reused)
        if ctl.det_reused:
            D.yolo_raw_cached(img)
            assert len(calls) == n0                              # no inference on a re-used frame
    assert reused == [False, True, False, True, False, True]
    assert D.reuse_last(np.zeros((2, 2, 3), np.uint8)) is True
    D._last.clear()
    assert D.reuse_last(np.zeros((2, 2, 3), np.uint8)) is False
