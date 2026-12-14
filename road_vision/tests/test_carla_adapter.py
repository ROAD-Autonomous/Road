"""R8-27: CARLA harness checks on the box (CARLA 미검증): adapter math, scenario table, import + one short end-to-end
row against tests/fake_carla.py (a stub of the carla API, not a CARLA simulation)."""
import csv, math, os, sys, importlib
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import adapter as A
from carla_bridge import config as K
from tests import fake_carla

def test_camera_matches_config(monkeypatch):
    at = A.camera_attributes()
    assert (at["image_size_x"], at["image_size_y"]) == ("640", "360")
    assert abs(float(at["fov"]) - 90.0) < 1e-3                      # F = 320 px at 640 px width
    # Active calibrated mount (respects Fuso Rosa calib.json K.ORIGIN_H when loaded)
    m = A.camera_mount(ego_extent_x=6.1, ego_extent_z=1.6, ego_center_z=1.6)
    exp_z = float(C.CAM_H - (K.ORIGIN_H if K.ORIGIN_H is not None else 0.0))
    assert m["x"] == pytest.approx(6.1) and m["z"] == pytest.approx(exp_z) and m["pitch"] == K.CAM_PITCH_DEG
    # Uncalibrated fallback (K.ORIGIN_H=None -> derived from bbox center_z - extent_z)
    monkeypatch.setattr(K, "ORIGIN_H", None)
    m0 = A.camera_mount(ego_extent_x=6.1, ego_extent_z=1.6, ego_center_z=1.6)
    assert m0["z"] == pytest.approx(C.CAM_H)
    m1 = A.camera_mount(ego_extent_x=6.1, ego_extent_z=1.6, ego_center_z=1.8)
    assert m1["z"] == pytest.approx(C.CAM_H - 0.2)

def test_image_bgra_to_bgr():
    a = np.zeros((C.IMG_H, C.IMG_W, 4), np.uint8); a[..., 0], a[..., 1], a[..., 2], a[..., 3] = 10, 20, 30, 255
    b = A.image_to_bgr(a.tobytes())
    assert b.shape == (C.IMG_H, C.IMG_W, 3) and b.flags["C_CONTIGUOUS"] and tuple(b[5, 7]) == (10, 20, 30)
    with pytest.raises(ValueError):
        A.image_to_bgr(b"\x00" * 12)

def test_control_mapping(monkeypatch):
    # 1. Active Fuso Rosa calibrated mapping (matches K.THR_MAP / K.BRK_MAP / K.WHEELBASE_EFF)
    th, br, st = A.control_from_cmd(math.radians(7.0), 0.75, max_steer_deg=70.0)
    exp_steer = math.atan((K.WHEELBASE_EFF / C.WHEELBASE) * math.tan(math.radians(7.0))) if K.WHEELBASE_EFF else math.radians(7.0)
    assert th == pytest.approx(A.pedal_for(0.75, K.THR_MAP)) and br == 0.0
    assert st == pytest.approx(K.STEER_SIGN_SIM_TO_CARLA * exp_steer / math.radians(70.0))
    assert st < 0.0                                                 # left wheel angle -> CARLA steer negative (left)
    th, br, st = A.control_from_cmd(-math.radians(80.0), -2.5, max_steer_deg=70.0)
    assert th == 0.0 and br == pytest.approx(A.pedal_for(2.5, K.BRK_MAP)) and st == 1.0
    max_brk_a = max(float(a) for _, a in K.BRK_MAP)
    assert A.control_from_cmd(0.0, -(max_brk_a + 1.0))[1] == 1.0
    assert A.control_from_cmd(0.0, 0.05, v=1.0)[:2] == (0.0, 0.0)  # coast band
    assert A.control_from_cmd(0.0, 0.0, v=0.0)[:2] == (0.0, 1.0)   # hold at standstill

    # 2. Uncalibrated linear default tables (original R8-27 linear contract)
    monkeypatch.setattr(K, "THR_MAP", [[0.0, 0.0], [1.0, K.A_THR_MAX]])
    monkeypatch.setattr(K, "BRK_MAP", [[0.0, 0.0], [1.0, K.A_BRK_MAX]])
    monkeypatch.setattr(K, "WHEELBASE_EFF", None)
    th, br, st = A.control_from_cmd(math.radians(7.0), 0.75, max_steer_deg=70.0)
    assert (th, br) == (0.5, 0.0) and st == pytest.approx(-0.1)
    th, br, st = A.control_from_cmd(-math.radians(140.0), -2.5, max_steer_deg=70.0)
    assert (th, br) == (0.0, 0.5) and st == 1.0
    assert A.control_from_cmd(0.0, -9.0)[1] == 1.0

def test_route_frame_roundtrip():
    pts = [(100.0 + i * math.cos(math.radians(30)), 50.0 + i * math.sin(math.radians(30)), 30.0) for i in range(200)]
    r = A.RouteFrame(pts)
    x, y, yaw = r.pose(42.0, 1.5)                                    # 1.5 m LEFT of the centre
    s, d, _ = r.project(x, y)
    assert s == pytest.approx(42.0, abs=1e-6) and d == pytest.approx(1.5, abs=1e-6) and yaw == pytest.approx(30.0)
    # CARLA is left-handed (y right): heading 0 deg (east = +x), a point at +y lies to the RIGHT -> d < 0
    r0 = A.RouteFrame([(float(i), 0.0, 0.0) for i in range(50)])
    assert r0.project(10.0, 2.0)[1] == pytest.approx(-2.0)

def test_scenario_table():
    from eval import carla_run as R
    rows = R.scenario_table()
    assert [s["name"] for s in rows] == R.ROWS and len(rows) == 13
    assert all(R.route_need_m(s) > 100 for s in rows)
    assert R.judge(dict(collision=False, unnecessary_brakes=0, lane_departures=0, route_complete=True, ped_min_dist_m=2.5,
                        stop_err_m=1.0)) == (False, True)

@pytest.fixture
def mocked_carla(monkeypatch):
    monkeypatch.setitem(sys.modules, "carla", fake_carla)
    return fake_carla

def test_collect_autolabel_imports(mocked_carla):
    m = importlib.import_module("carla_bridge.collect_autolabel")
    K = m.build_projection_matrix(640, 360, 90.0)
    assert K[0, 0] == pytest.approx(C.F)

@pytest.mark.parametrize("name", ["s3_occluded", "s4_normal_stop", "s10_traffic_light"])
def test_run_row_against_stub(mocked_carla, name):
    from eval import carla_run as R
    sc = next(s for s in R.scenario_table() if s["name"] == name)
    sc["max_t"] = 1.0
    client = fake_carla.Client(); world = client.get_world()
    r = R.run_row(client, world, fake_carla, sc)
    assert r["scenario"] == name and r["frames"] >= 15 and isinstance(r["pass_strict"], bool)

# ---- R10 ------------------------------------------------------------------------------------------------------------
def test_rear_axle_dx_from_fake_wheels():
    ego = fake_carla.World().spawn_actor(fake_carla.BP("vehicle.mitsubishi.fusorosa"), fake_carla.Transform(fake_carla.Location(10, 0, 0)))
    assert A.rear_axle_dx(ego.get_physics_control(), ego.get_transform()) == pytest.approx(-1.0)   # fake rear wheels x-100 cm

def test_gt_lateral_rear_axle_sign_and_lever():
    """Bus yawed +5 deg (CARLA: clockwise = to the RIGHT, y right) with its rear axle on the lane centre (y = 0):
    rear-axle GT 0; the front point (old R8 reference, +6.14 m ahead) reads 6.14 sin 5 deg = 0.535 m to the RIGHT (d < 0),
    i.e. a 'lane departure' (> 0.5 m) that the sim's rear-axle definition does not count."""
    from eval import carla_run as R
    route = A.RouteFrame([(float(i), 0.0, 0.0) for i in range(100)])
    rear_dx, front_dx, yaw = -1.0, 5.14, 5.0
    ox, oy = A.point_ahead(30.0, 0.0, yaw, -rear_dx)             # origin such that the rear axle is at (30, 0)
    assert R.gt_lateral(route, ox, oy, yaw, rear_dx)[1] == pytest.approx(0.0, abs=1e-9)
    d_front = R.gt_lateral(route, ox, oy, yaw, front_dx)[1]
    assert d_front == pytest.approx(-(front_dx - rear_dx) * math.sin(math.radians(yaw)), abs=1e-6) and d_front < -0.5
    assert R.gt_lateral(route, 30.0, 1.2, 0.0, rear_dx)[1] == pytest.approx(-1.2)   # +y = right -> negative

def test_lane_only_row_preroll_and_dump(mocked_carla, tmp_path, monkeypatch):
    from eval import carla_run as R
    teleports = []
    orig = fake_carla.Actor.set_target_velocity
    def spy(self, v):
        teleports.append(math.hypot(v.x, v.y)); orig(self, v)
    monkeypatch.setattr(fake_carla.Actor, "set_target_velocity", spy)
    sc = R.lane_only()
    assert sc["name"] == "lane_only" and not sc["cars"] and not sc.get("peds")
    sc["max_t"] = 2.0
    client = fake_carla.Client(); world = client.get_world()
    r = R.run_row(client, world, fake_carla, sc, dump_n=10, dump_root=str(tmp_path))
    assert all(v == 0.0 for v in teleports)                       # no instant v0
    pre = r["preroll"]
    assert pre["reached_v0"] and pre["v_start"] >= 0.9 * sc["v0"] and pre["t_s"] > 1.0 and abs(pre["lat_start_m"]) < 0.3
    assert r["lat_ref"] == "rear_axle" and r["rear_axle_dx_m"] == pytest.approx(-1.0)
    d = r["dump"]; name = os.path.basename(d)
    assert name.startswith("dump_lane_only_") and os.path.dirname(d) == str(tmp_path)
    assert not ({"dist", "build", "out", "target", "coverage", ".cache"} & set(os.path.relpath(d, tmp_path).split(os.sep)))
    rows = list(csv.DictReader(open(os.path.join(d, "frames.csv"), encoding="utf-8")))
    assert len(rows) == r["frames"] and set(rows[0]) >= {"t", "gt_lat_m", "est_lat_m", "steer_rad", "v", "brake_reason"}
    assert float(rows[0]["v"]) >= 0.9 * sc["v0"]                  # scored timeline starts at speed
    pngs = sorted(f for f in os.listdir(d) if f.endswith(".png"))
    assert len([f for f in pngs if f.startswith("raw_")]) == len([f for f in pngs if f.startswith("overlay_")]) == -(-r["frames"] // 10)
