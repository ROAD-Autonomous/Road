"""R34 item 6: eval/data_check.py on recorder-format runs (synthetic + a fake-CARLA expert run)."""
import json, os
import numpy as np
import pytest
from carla_bridge.recorder import Recorder
from eval import data_check as DC


def make_run(root, name, n=40, junction=(10, 18), weather=None, expert=False, seg=True):
    d = os.path.join(root, name)
    r = Recorder(d, 10.0, dict(map="Town10HD_Opt", row="route9", weather=weather or {}, driver="expert" if expert else "vision"),
                 0.05)
    img = np.full((60, 80, 3), 90, np.uint8)
    for i in range(n):
        assert r.due()
        lab = dict(t=round(i * 0.1, 2), route_s=100.0 + i, v=5.0, e_cam_m=0.1, e_rear_m=0.05, psi_rad=0.01, W_m=1.75,
                   lane_w_m=3.5, mark_left="Solid", mark_right="Broken" if i % 2 else "Solid",
                   in_junction=junction[0] <= i < junction[1], junction_ahead_m=None if i >= junction[0] else float(junction[0] - i),
                   tl_state="none", next_stop="stop2", next_stop_m=50.0 - i, ctl_junction="LANE", cmd="L" if i > 5 else None)
        if expert:
            lab.update(driver="expert", expert_steer=0.01, expert_steer_rad=0.01, expert_accel=0.3,
                       noise_steer=0.1 if i % 4 == 0 else 0.0)
        r.write(img, np.zeros((60, 80), np.uint8) if seg else None, lab)
        r.due()                                              # 20 Hz ticks, 10 Hz frames
    r.close()
    return d


def test_clean_runs_pass_with_summary(tmp_path, capsys):
    make_run(str(tmp_path), "a", weather=dict(sun_altitude_angle=60, precipitation=0))
    make_run(str(tmp_path), "b", expert=True, weather=dict(sun_altitude_angle=-10, precipitation=60))
    rc = DC.main([str(tmp_path), "--overlays", "5"])
    out = capsys.readouterr().out
    assert rc == 0, out
    rep = json.load(open(tmp_path / "_check" / "data_check.json"))
    s = rep["summary"]
    assert s["runs"] == 2 and s["frames"] == 80 and s["errors"] == 0 and s["overlays"] == 5
    assert s["weather"] == {"day": 1, "night+rain": 1}
    assert s["junction_passes"] == 2 and s["junction_frames"] == 16
    b = next(r for r in rep["runs"] if r["run"] == "b")
    assert b["noise_share"] == 0.25 and b["step_s"] == 0.1 and b["dt_median_s"] == 0.1
    assert b["junction"]["frames_within_30m"] == 10 and b["junction"]["positions_route_s"] == [110, 120]
    assert "mark_right: Solid 40 (50%), Broken 40 (50%)" in out
    assert len(os.listdir(tmp_path / "_check" / "overlays")) == 5


def test_hard_errors_are_reported(tmp_path, capsys):
    d = make_run(str(tmp_path), "bad")
    os.remove(os.path.join(d, "rgb", "000007.jpg"))         # (synthetic test data in tmp only)
    os.remove(os.path.join(d, "seg", "000009.png"))
    rows = [json.loads(x) for x in open(os.path.join(d, "labels.jsonl"))]
    rows[20]["t"] = rows[19]["t"]                            # stalled clock
    rows[30]["t"] = rows[29]["t"] + 1.0                       # gap (warning)
    rows[3]["e_cam_m"] = 9.0                                  # out of range (warning)
    open(os.path.join(d, "labels.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
    rep, _ = DC.check_run(d)
    e = " | ".join(rep["errors"]); w = " | ".join(rep["warnings"])
    assert "1 labels without rgb JPEG" in e and "1 labels without semantic PNG" in e and "non-increasing" in e
    assert "time gaps" in w and "e_cam_m: 1 outside" in w
    assert DC.main([str(tmp_path), "--overlays", "3"]) == 1


def test_counts_and_order(tmp_path):
    d = make_run(str(tmp_path), "x", n=12, seg=False, junction=(100, 100))
    rep, _ = DC.check_run(d)
    assert rep["errors"] == [] and rep["seg"] == 0 and "no junction pass in this run" in rep["warnings"]
    rows = [json.loads(x) for x in open(os.path.join(d, "labels.jsonl"))]
    rows[4], rows[5] = rows[5], rows[4]
    open(os.path.join(d, "labels.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
    rep, _ = DC.check_run(d)
    assert any("label n not" in x for x in rep["errors"])
    assert DC.run_dirs(d) == [d] and DC.run_dirs(str(tmp_path)) == [d]
    assert DC.weather_bucket({}) == "unknown" and DC.weather_bucket(dict(sun_altitude_angle=10, fog_density=50)) == "low_sun+fog"


def test_never_deletes_frames():
    src = open(os.path.join(os.path.dirname(DC.__file__), "data_check.py"), encoding="utf-8").read()
    for bad in ("os.remove", "unlink", "rmtree", "os.rename", "shutil.move"):
        assert bad not in src


def test_fake_carla_expert_run_passes(monkeypatch, tmp_path):
    from tests import fake_carla
    from eval import carla_route as CR, carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    c = fake_carla.Client(); w = c.get_world()
    r = R.run_row(c, w, fake_carla, dict(R.route9(), v0=0.0), dump_root=str(tmp_path), seg=dict(start_s=200.0, end_s=240.0, jit=(0.0, 0.0)),
                  record=dict(dir=str(tmp_path / "rec"), hz=10.0), expert=dict(noise="triangular:steer=0.3,p=0.5", seed=0))
    assert "error" not in r, r
    rep, labs = DC.check_run(DC.run_dirs(str(tmp_path / "rec"))[0])
    assert rep["errors"] == [] and rep["frames"] == rep["rgb"] == rep["seg"] > 10 and "noise_share" in rep
