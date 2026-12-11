"""R35 item 2: learned lateral head pipeline (train/lathead + road_vision/perception/lathead.py + lat_filter wiring).
The torch parts (train / export) run when torch is importable (box: /workspace/venv_torch/bin/python -m pytest ...);
everything else runs in the plain test env."""
import json, os
import numpy as np
import pytest
from road_vision import config as C
from road_vision.perception import latfilter as LF
from train.lathead import dataset as D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fake_dump(monkeypatch, tmp_path, segs=((200.0, 260.0), (300.0, 340.0)), reps=2):
    """Recorder dumps from tests/fake_carla.py segment runs (uniform grey frames, real recorder labels)."""
    from tests import fake_carla
    from eval import carla_route as CR, carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    rec = tmp_path / "rec"
    for k, (a, b) in enumerate(segs):
        for j in range(reps):
            client = fake_carla.Client(); world = client.get_world()
            r = R.run_row(client, world, fake_carla, dict(R.route9(), v0=0.0), dump_root=str(tmp_path / "dump"),
                          seg=dict(start_s=a, end_s=b, jit=(0.2 * j, 1.0)),
                          record=dict(dir=str(rec), hz=10.0))
            assert "error" not in r, r
            import time; time.sleep(1.05)                    # run dirs are named to the second
    return str(rec)


def test_parse_and_split_by_segment():
    assert D.parse_run("route_ppt_20261130_013758_s330") == dict(row="route_ppt", ts="20261130_013758", seg=330.0)
    assert D.parse_run("route9_20261130_013758")["seg"] is None
    names = [f"route_ppt_20261130_0{i:05d}_s{s}" for i, s in enumerate([330, 330, 330, 119, 119, 545, 545] * 3)] + \
            [f"route9_20261130_1{i:05d}" for i in range(12)]
    sp = D.split_runs(names, key="segment", val=0.2, test=0.2, seed=3)
    side = {r: k for k, v in sp.items() for r in v}
    for s in (330, 119, 545):                                     # all reps of a segment on one side
        assert len({side[r] for r in names if r.endswith(f"_s{s}")}) == 1
    assert sorted(sum(sp.values(), [])) == sorted(names)
    sp2 = D.split_runs(names + ["route9_20261201_000000"], key="segment", val=0.2, test=0.2, seed=3)
    assert all(r in sp2[k] for k, v in sp.items() for r in v)     # stable when runs are added
    sp3 = D.split_runs(names, test_globs=["*_s545"])
    assert all(r in sp3["test"] for r in names if r.endswith("_s545"))


def test_fake_carla_dump_loads(monkeypatch, tmp_path):
    rec = _fake_dump(monkeypatch, tmp_path, segs=((200.0, 240.0),), reps=1)
    frames, sp = D.load([rec], key="segment", val=0.0, test=0.0)
    (run, fr), = frames.items()
    assert run.endswith("_s200") and len(fr) > 10
    f = fr[0]
    assert os.path.exists(f["path"]) and f["path"].endswith(".jpg") and len(f["y"]) == 3 and f["y"][0] is not None
    assert all(195.0 < x["route_s"] < 255.0 for x in fr)


def test_latfilter_takes_the_head_as_a_measurement():
    for r31 in (False, True):
        f = LF.LatFilter(r31=r31)
        f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)      # init on est 0
        for _ in range(60):                                       # est lost; the head says 0.8 m left, sd 0.1
            e, sd, psi, W, acc = f.step(5.0, 0.0, 0.05, "LANE", None, 0.0, None, None,
                                        cnn=dict(e=0.8, sd_e=0.1, psi=0.0, sd_psi=0.01))
        assert abs(e - 0.8) < 0.1 and acc & 8, (r31, e, acc)
        g = LF.LatFilter(r31=r31); g.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)
        e0, *_ = g.step(5.0, 0.0, 0.05, "LANE", None, 0.0, None, None)
        assert abs(e0) < 0.05                                     # no head -> no pull


def test_head_r_floor_and_turn():
    f = LF.LatFilter(r31=True); f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)
    tight = LF.LatFilter(r31=True); tight.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)
    e1, *_ = f.step(5.0, 0.0, 0.05, "LANE", None, 0.0, None, None, cnn=dict(e=0.5, sd_e=0.01, psi=None, sd_psi=1, r_e=2.0))
    e2, *_ = tight.step(5.0, 0.0, 0.05, "LANE", None, 0.0, None, None, cnn=dict(e=0.5, sd_e=0.01, psi=None, sd_psi=1, r_e=0.05))
    assert 0 < e1 < e2                                            # a larger R floor pulls less
    t = LF.LatFilter(r31=True); t.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)
    out = t.step(5.0, 0.0, 0.05, "TURN", None, 0.0, None, None, cnn=dict(e=1.0, sd_e=0.1, psi=0.0, sd_psi=0.01))
    assert out[0] is None and out[4] == 0                         # TURN: no filter output, head unused


def test_opts_default_off_and_missing_model_is_loud(tmp_path):
    assert C.OPTS_DEFAULT["lat_head"] == "off" and C.OPTS_DEFAULT["lat_head_model"] is None
    from road_vision.perception.lathead import LatHead
    with pytest.raises(FileNotFoundError):
        LatHead(str(tmp_path / "none.onnx"))


def test_planner_lat_head_hook(monkeypatch):
    from road_vision.control import planner as P
    from road_vision.perception import lathead as LH

    class Fake:
        def __init__(self, path=None, threads=1):
            self.ms = 0.5
        def __call__(self, img):
            return dict(e=0.4, psi=0.01, W=3.2, sd_e=0.2, sd_psi=0.02, sd_W=0.3)
    monkeypatch.setattr(LH, "LatHead", Fake)
    monkeypatch.setitem(C.OPTS, "lat_head_every", 2)
    ctl = object.__new__(P.Controller)                            # _lat_head only needs dbg_r25 + C.OPTS
    ctl.dbg_r25 = {}
    o1 = ctl._lat_head(np.zeros((360, 640, 3), np.uint8)); o2 = ctl._lat_head(np.zeros((360, 640, 3), np.uint8))
    assert o1["e"] == 0.4 and o1["r_e"] == 0.3 and o2 is None and ctl.dbg_r25["lh_ms"] == 0.5


def test_e2e_train_export_eval_runtime(monkeypatch, tmp_path):
    pytest.importorskip("torch"); pytest.importorskip("onnx")
    from train.lathead import train as T, eval_images as E
    from road_vision.perception.lathead import LatHead
    rec = _fake_dump(monkeypatch, tmp_path)
    out = tmp_path / "run"
    assert T.main([rec, "--out", str(out), "--model", "tiny", "--epochs", "1", "--bs", "16", "--workers", "0",
                   "--val", "0", "--test_frac", "0", "--test", "*_s300"]) == 0
    sp = json.load(open(out / "split.json"))
    assert sp["test"] and all(r.endswith("_s300") for r in sp["test"]) and all(r.endswith("_s200") for r in sp["train"])
    res = json.load(open(out / "eval_test.json"))
    assert res["all"]["n"] > 10 and res["all"]["e_m"]["cnn"]["n"] == res["all"]["n"]
    frames, _ = D.load([rec], val=0.0, test=0.0)
    w = E.run(str(out / "lathead.onnx"), [f for v in frames.values() for f in v], windows=("route9:300:320", "route_ppt:401:406"))
    assert w["windows"]["route9:300:320"]["n"] > 0 and w["windows"]["route_ppt:401:406"]["n"] == 0
    h = LatHead(str(out / "lathead.onnx"))
    o = h(np.full((360, 640, 3), 128, np.uint8))
    assert set(o) == {"e", "psi", "W", "sd_e", "sd_psi", "sd_W"} and o["sd_e"] > 0 and h.ms < 50.0
