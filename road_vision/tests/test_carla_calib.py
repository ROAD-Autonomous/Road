"""R8-28b: carla_calib against the deterministic fake physics (known truth), config overrides, adapter use (CARLA 미검증)."""
import json, math, os, sys
import pytest
sys.path.insert(0, os.path.dirname(__file__))
import fake_carla as fc
sys.modules.setdefault("carla", fc)
from carla_bridge import adapter as A, config as K
from road_vision import config as C

@pytest.fixture(autouse=True)
def defaults_after():
    yield
    K.apply_calib(os.path.join(os.path.dirname(__file__), "no_such_calib.json"))

def test_measure_recovers_fake_truth():
    from eval import carla_calib as cc
    w = fc.World(); tf = fc.Transform(fc.Location(10, 0, 0), fc.Rotation(yaw=0))
    ego = w.spawn_actor(w.get_blueprint_library().find("vehicle.mitsubishi.fusorosa"), tf)
    r = cc.measure(fc, w, ego, tf, 120.0)
    assert all(r[k]["status"] == "PASS" for k in ("origin_h", "thr_map", "brk_map", "wheelbase_eff"))
    for p, a in r["thr_map"]["value"][1:]:
        assert a == pytest.approx(fc.FAKE_THR_A * p ** fc.FAKE_THR_EXP, rel=0.02)
    for p, a in r["brk_map"]["value"][1:]:
        assert a == pytest.approx(fc.FAKE_BRK_A * p, rel=0.02)
    assert r["wheelbase_eff"]["value"] == pytest.approx(fc.FAKE_L_EFF, rel=0.01)
    assert r["origin_h"]["value"] == pytest.approx(0.0, abs=1e-6)

def test_helpers():
    from eval import carla_calib as cc
    assert cc.monotone_map([[0.2, 0.0], [0.4, 0.5], [0.6, 0.49], [1.0, 1.2]], 1.5) == [[0, 0], [0.4, 0.5], [1.0, 1.2]]
    assert cc.monotone_map([[0.2, None]], 1.5) == [[0.0, 0.0], [1.0, 1.5]]
    assert cc.wheelbase_from_turn(3.0, math.degrees(3.0 / 15.0), 0.3, 70.0) == pytest.approx(15.0 * math.tan(math.radians(21.0)))
    assert cc.wheelbase_from_turn(3.0, 0.0, 0.3, 70.0) is None

def test_config_overrides_only_pass(tmp_path):
    assert K.apply_calib(str(tmp_path / "absent.json")) == {} and K.THR_MAP == [[0.0, 0.0], [1.0, K.A_THR_MAX]]
    p = tmp_path / "calib.json"
    p.write_text(json.dumps(dict(thr_map=dict(value=[[0, 0], [0.5, 0.4], [1.0, 2.0]], status="PASS"),
                                 brk_map=dict(value=[[0, 0], [1.0, 9.9]], status="WARN"),
                                 wheelbase_eff=dict(value=5.2, status="PASS"), origin_h=dict(value=0.4, status="PASS"))))
    ap = K.apply_calib(str(p))
    assert set(ap) == {"THR_MAP", "WHEELBASE_EFF", "ORIGIN_H"} and K.BRK_MAP == [[0.0, 0.0], [1.0, K.A_BRK_MAX]]
    th, br, _ = A.control_from_cmd(0.0, 0.4, 70.0, 5.0)
    assert th == pytest.approx(0.5) and br == 0.0                       # inverse of the measured table
    th, br, _ = A.control_from_cmd(0.0, 3.0, 70.0, 5.0)
    assert th == 1.0                                                     # beyond the table -> full pedal
    _, br, _ = A.control_from_cmd(0.0, -2.5, 70.0, 5.0)
    assert br == pytest.approx(0.5)                                      # WARN brake entry ignored -> default 5.0 linear
    d = math.radians(5.0)
    _, _, st = A.control_from_cmd(d, 0.0, 70.0, 5.0)                     # same curvature on the shorter CARLA wheelbase
    assert st == pytest.approx(-math.atan(5.2 / C.WHEELBASE * math.tan(d)) / math.radians(70.0))
    assert A.camera_mount(6.0, 1.5, 1.5)["z"] == pytest.approx(C.CAM_H - 0.4)

def test_main_writes_and_applies(tmp_path, monkeypatch):
    from eval import carla_calib as cc
    monkeypatch.setattr(sys, "argv", ["carla_calib", "--out", str(tmp_path), "--timeout", "60"])
    cc.main()
    d = json.loads((tmp_path / "calib.json").read_text(encoding="utf-8"))
    assert d["wheelbase_eff"]["status"] == "PASS" and K.WHEELBASE_EFF == d["wheelbase_eff"]["value"]

# ---- R9 -------------------------------------------------------------------------------------------------------------
REAL_THR = [[0.2, 0.043], [0.4, 0.501], [0.6, 1.437], [0.8, 3.032], [1.0, 4.69]]   # CARLA 0.9.15 fusorosa, laptop 2026-11-23

def test_real_carla_throttle_table_passes_sanity():
    from eval import carla_calib as cc
    tmap = cc.monotone_map(REAL_THR, K.A_THR_MAX)
    assert tmap == [[0.0, 0.0]] + REAL_THR
    assert cc.in_range(tmap[-1][1], cc.SANE["thr_max"])                  # R8-28b's (0.3, 4.0) rejected it
    assert not cc.in_range(9.0, cc.SANE["thr_max"]) and not cc.in_range(0.2, cc.SANE["thr_max"])

def test_fake_reproduces_teleport_slip():
    """The R8 brake start (set_target_velocity to 8 m/s): the body stops within a few ticks whatever the brake level."""
    for br in (0.2, 1.0):
        w = fc.World(); ego = w.spawn_actor(fc.BP("vehicle.mitsubishi.fusorosa"), fc.Transform(fc.Location(10, 0, 0)))
        ego.set_target_velocity(fc.Vector3D(8.0, 0.0, 0.0))
        n = 0
        while math.hypot(ego.vel.x, ego.vel.y) > 1.0:
            ego.apply_control(fc.VehicleControl(brake=br)); w.tick(); n += 1
        assert n <= 7

def test_brake_run_drives_up_and_fits_before_stop():
    from eval import carla_calib as cc
    w = fc.World(); tf = fc.Transform(fc.Location(10, 0, 0), fc.Rotation(yaw=0))
    ego = w.spawn_actor(w.get_blueprint_library().find("vehicle.mitsubishi.fusorosa"), tf)
    cal = cc.Calib(fc, w, ego, tf, 120.0, float("inf"))
    for br in (0.2, 1.0):
        d, n, v0 = cal.brake_run(br)
        assert v0 >= cc.BRK_V0 and n >= cc.BRK_MIN_N
        assert d == pytest.approx(fc.FAKE_BRK_A * br, rel=0.02)

def test_calib_json_pass_tables_drive_adapter_commands(tmp_path):
    """A calib.json with PASS thr/brk tables, loaded at import (ROAD_CARLA_CALIB) as carla_run does, changes the
    adapter's pedal for a target accel to the table inverse; the default linear map would give a different pedal."""
    import subprocess
    brk = [[0.0, 0.0], [0.2, 1.2], [0.6, 3.6], [1.0, 6.0]]
    p = tmp_path / "calib.json"
    p.write_text(json.dumps(dict(thr_map=dict(value=[[0.0, 0.0]] + REAL_THR, status="PASS"),
                                 brk_map=dict(value=brk, status="PASS"))), encoding="utf-8")
    code = ("import sys, json; sys.path.insert(0, 'tests'); import fake_carla as fc; sys.modules['carla'] = fc\n"
            "from carla_bridge import adapter as A, config as K\n"
            "class Ctl:\n    def step(self, img, v): return 0.0, ACC\n"
            "out = {}\n"
            "for ACC in (1.0, 4.69, -2.4):\n"
            "    th, br, st, _, acc, _ = A.Driver(Ctl(), 70.0).step(None, 5.0); out[str(ACC)] = [th, br]\n"
            "print(json.dumps(dict(applied=sorted(K.CALIB_APPLIED), out=out)))")
    env = dict(os.environ, ROAD_CARLA_CALIB=str(p))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = json.loads(subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True).stdout)
    assert r["applied"] == ["BRK_MAP", "THR_MAP"]
    th, br = r["out"]["1.0"]
    assert br == 0.0 and th == pytest.approx(0.4 + 0.2 * (1.0 - 0.501) / (1.437 - 0.501), abs=1e-6)   # 0.507
    assert abs(th - 1.0 / K.A_THR_MAX) > 0.1                            # default map would say 0.667
    assert r["out"]["4.69"][0] == pytest.approx(1.0)
    th, br = r["out"]["-2.4"]
    assert th == 0.0 and br == pytest.approx(0.4)                       # default 5.0 linear would say 0.48

def test_reports_ascii_json_and_utf8_stdout(tmp_path):
    """PowerShell 5.1 / cp949: calib.json is pure ASCII (Korean as \\uXXXX, round-trips), and a script whose stdout
    encoding is a narrow code page still prints Korean (as UTF-8) instead of crashing with UnicodeEncodeError."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = ("import sys; sys.path.insert(0, 'tests'); import fake_carla as fc; sys.modules['carla'] = fc\n"
            f"sys.argv = ['carla_calib', '--out', {str(tmp_path)!r}, '--timeout', '60']\n"
            "from eval import carla_calib as cc; cc.main()")
    r = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True,
                       env=dict(os.environ, PYTHONIOENCODING="ascii"))
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    out = r.stdout.decode("utf-8")                                          # strict: must be valid UTF-8
    assert "정상 범위" in out and "저장" in out
    raw = (tmp_path / "calib.json").read_bytes()
    assert raw.isascii() and "\\u" in raw.decode("ascii")
    d = json.loads(raw.decode("ascii"))
    assert "원점 z" in d["origin_h"]["detail"]
