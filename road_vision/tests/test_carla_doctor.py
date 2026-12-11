"""R8-28: carla_doctor against tests/fake_carla (CARLA 미검증), pitch warp / focal / frame-queue helpers, API name check."""
import math, os, queue, subprocess, sys, types
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(__file__))
import fake_carla
sys.modules.setdefault("carla", fake_carla)
from carla_bridge import adapter as A, config as K
from road_vision import config as C

def test_doctor_all_pass_on_fake(tmp_path):
    from eval import carla_doctor
    D, out = carla_doctor.run(fake_carla, out=str(tmp_path))
    res = {r["check"]: r["result"] for r in D.rows}
    assert D.fail == 0, D.rows
    for k in ("connect", "version", "map", "sync_on", "spawn_ego", "camera_frame", "tick_latency", "control_sign", "cleanup"):
        assert res[k] == "PASS", (k, D.rows)
    assert (tmp_path / "doctor_frame.png").exists()

def test_doctor_reports_failures(tmp_path):
    from eval import carla_doctor
    class OldClient(fake_carla.Client):
        server_version = "0.9.14"
    mod = types.SimpleNamespace(**{k: getattr(fake_carla, k) for k in dir(fake_carla) if not k.startswith("_")})
    mod.Client = OldClient
    D, _ = carla_doctor.run(mod, out=str(tmp_path))
    assert D.fail == 1 and [r for r in D.rows if r["result"] == "FAIL"][0]["check"] == "version"
    class Down:
        def __init__(self, *a, **k): raise RuntimeError("time-out of 10000ms while waiting for the simulator")
    mod.Client = Down
    D, _ = carla_doctor.run(mod, out=str(tmp_path))
    assert D.fail == 1 and D.rows[0]["check"] == "connect" and D.rows[0]["hint"]

def test_focal_and_pitch_conventions():
    assert abs(A.focal_from_fov(C.IMG_W, K.HFOV_DEG) - C.F) < 1e-9
    assert A.carla_pitch_deg(math.radians(0.5)) == pytest.approx(-0.5)      # sim nose-down + -> CARLA nose-up +
    img = np.zeros((C.IMG_H, C.IMG_W, 3), np.uint8); img[int(C.CY):, :] = 255   # horizon at CY (pitch 0)
    w = A.pitch_warp(img, math.radians(0.5))                                 # nose down: horizon moves UP by F tan(0.5 deg)
    row = int(np.argmax(w[:, C.IMG_W // 2, 0] > 127))
    assert row == pytest.approx(C.CY - C.F * math.tan(math.radians(0.5)), abs=1.0)

def test_get_frame_matches_and_times_out():
    from eval.carla_run import get_frame
    q = queue.Queue()
    for f in (3, 4, 5):
        q.put(types.SimpleNamespace(frame=f))
    assert get_frame(q, 5).frame == 5
    with pytest.raises(TimeoutError):
        get_frame(q, 6, timeout=0.05)

def test_api_names_fake_and_real():
    here = os.path.dirname(__file__)
    r = subprocess.run([sys.executable, os.path.join(here, "api_conformance.py"), "fake"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    real = "/tmp/carla_real/bin/python"                                      # throwaway venv with the real carla==0.9.15 wheel
    if not os.path.exists(real):
        pytest.skip("real carla wheel venv not present")
    r = subprocess.run([real, os.path.join(here, "api_conformance.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
