"""R36 item 2: recovery-data recorder mode (carla_bridge/recovery.py) + eval_images |e| bins. Harness only, fake CARLA."""
import json, math, os, types
import numpy as np
import pytest
from carla_bridge import recovery as RV


def test_parse_spec():
    assert RV.parse(None) is None and RV.parse("none") is None
    c = RV.parse("default")
    assert c["lat"] == (1.0, 4.0) and c["yaw"] == 10.0 and c["hold"] == (2.0, 5.0) and c["win"] == [(300.0, 430.0)] and c["turns"]
    c = RV.parse("lat=1:3,yaw=5,gap=20:40,w=2,win=10:20,win=50:60,turns=0")
    assert c["win"] == [(10.0, 20.0), (50.0, 60.0)] and not c["turns"] and c["hold"] == (0.0, 0.0)
    for bad in ("foo=1", "lat=4:1", "lat=1:9", "yaw=45", "w=0.5", "hold=1:60"):
        with pytest.raises(ValueError):
            RV.parse(bad)


def test_windows_add_turn_entries():
    c = RV.parse("win=300:430")
    w = RV.windows(c, [(150.0, 170.0, "left", 90.0)], s0=29.0)
    assert w == [(300.0, 430.0), (154.0, 189.0)]
    assert RV.windows(RV.parse("win=300:430,turns=0"), [(150.0, 170.0, "left", 90.0)]) == [(300.0, 430.0)]


def test_kicker_schedule_weights_windows_and_waits_for_recovery():
    c = RV.parse("lat=1:4,yaw=10,gap=40:40,w=4,win=300:430,turns=0")
    k = RV.Kicker(c, np.random.default_rng(0), RV.windows(c))
    assert k.weight(350.0) == 4.0 and k.weight(250.0) == 1.0
    assert not k.due(100.0, 0.0, 0.0, 0.0) and k.s_next == pytest.approx(140.0)
    assert k.due(141.0, 5.0, 0.0, 0.0)
    k.done(141.0, 5.0, 2.0, 3.0)
    assert k.s_next == pytest.approx(181.0)
    assert not k.due(200.0, 6.0, 2.0, 0.0)                          # not recovered, < T_MAX
    assert k.due(200.0, 5.0 + RV.T_MAX, 2.0, 0.0)                   # T_MAX elapsed
    k.done(305.0, 20.0, -2.0, 0.0)
    assert k.s_next == pytest.approx(315.0)                         # inside the window: gap / w
    d, y = k.draw()
    assert 1.0 <= abs(d) <= 4.0 and abs(y) <= 10.0


def test_hold_offset_then_release():
    c = RV.parse("lat=2:2,yaw=0,hold=3:3,turns=0")
    k = RV.Kicker(c, np.random.default_rng(0))
    assert k.done(10.0, 1.0, 2.0, 0.0) == 3.0
    assert k.offset(2.0) == 2.0 and k.phase(2.0) == "hold" and not k.due(500.0, 2.0, 0.0, 0.0)
    assert k.offset(4.1) == 0.0 and k.phase(4.1) == "recover"


def test_fit_shrinks_offset_to_road():
    k = RV.Kicker(RV.parse("lat=1:4"), np.random.default_rng(0))
    assert k.fit(3.6, lambda d: abs(d) <= 2.0) == pytest.approx(1.6)
    assert k.fit(-3.6, lambda d: d > 0) is None
    assert k.fit(1.5, lambda d: True) == 1.5


def test_kinematic_yield_hold_adds_off_centre_frames():
    a = RV.kinematic_yield(v=6.0, n=40, hold=(0.0, 0.0))
    b = RV.kinematic_yield(v=6.0, n=40, hold=(2.0, 5.0))
    assert b["frames_gt_e_per_kick"]["mean"] > a["frames_gt_e_per_kick"]["mean"] + 15


def test_expert_pursues_the_offset_line():
    from carla_bridge import expert as XP
    from carla_bridge.adapter import RouteFrame
    rt = RouteFrame([(float(i), 0.0, 0.0) for i in range(400)])
    st0, *_ = XP.pure_pursuit(rt, 50.0, 0.0, 0.0, 5.0, 6.0)
    st1, *_ = XP.pure_pursuit(rt, 50.0, 0.0, 0.0, 5.0, 6.0, d_off=2.0)
    assert abs(st0) < 1e-9 and st1 > 0.02                           # LEFT offset -> LEFT steer


def test_cli_recovery_cfg():
    from eval import carla_run as R
    ns = types.SimpleNamespace
    assert R.recovery_cfg(ns(recovery=None, driver="vision", seed=0)) is None
    with pytest.raises(SystemExit):
        R.recovery_cfg(ns(recovery="default", driver="vision", seed=0))
    c = R.recovery_cfg(ns(recovery="default", driver="expert", seed=3), rep=2)
    assert c["seed"] == 5 and c["spec"] == RV.DEFAULT and c["cfg"]["lat"] == (1.0, 4.0)


def test_segment_run_with_kicks_on_fake_carla(monkeypatch, tmp_path):
    from tests import fake_carla
    from eval import carla_route as CR, carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    client = fake_carla.Client(); world = client.get_world()
    cfg = RV.parse("lat=2:3,yaw=8,gap=15:20,w=3,hold=1:2,win=250:330,turns=0")
    r = R.run_row(client, world, fake_carla, dict(R.route9(), v0=0.0), dump_root=str(tmp_path),
                  seg=dict(start_s=200.0, end_s=360.0, jit=(0.0, 0.0)), record=dict(dir=str(tmp_path / "rec"), hz=10.0),
                  expert=dict(noise=None, seed=1), recovery=dict(cfg=cfg, spec="t", seed=1))
    assert "error" not in r, r
    assert r["expert"]["kicks"] >= 2 and r["expert"]["recovery"] == "t"
    run, = os.listdir(tmp_path / "rec")
    assert run.startswith("route9_rcv_") and run.endswith("_s200")
    from train.lathead import dataset as D
    assert D.parse_run(run)["row"] == "route9_rcv"
    assert json.load(open(tmp_path / "rec" / run / "meta.json"))["recovery"] == "t"
    lab = [json.loads(x) for x in open(tmp_path / "rec" / run / "labels.jsonl")]
    assert {"hold", "recover"} <= {x.get("rcv_phase") for x in lab}
    off = [x for x in lab if abs(x["e_cam_m"]) > 1.0]
    assert len(off) >= 10                                           # off-centre frames recorded with GT labels
    assert max(abs(x["e_cam_m"]) for x in lab) < 5.0


def test_eval_bins_and_off_centre_subset(monkeypatch):
    from train.lathead import eval_images as E
    fr = [dict(y=[e, 0.0, 3.5], junction="LANE", run="r", row="route9", route_s=1.0, path="x") for e in
          (0.1, 0.2, 0.7, 1.5, 3.0, 4.5, -2.5)]

    class H:
        spec = dict(w_train_mean=3.5)
    monkeypatch.setattr(E, "LatHead", lambda m: H())
    monkeypatch.setattr(E, "predict", lambda h, f: (np.zeros((len(f), 3)), np.ones((len(f), 3))))
    res = E.run("m.onnx", fr, windows=())
    assert {k: v["n"] for k, v in res["e_bins"].items()} == {"0-0.5": 2, "0.5-1": 1, "1-2": 1, "2-4": 2, "4-5": 1}
    assert res["off_centre"]["n"] == 4 and res["off_centre"]["e_m"]["cnn"]["med"] == pytest.approx(2.75)
    assert "|e| > 1 m" in E.table(res)
