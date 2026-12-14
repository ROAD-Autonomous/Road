"""Unit tests for Track A: 3-Camera Integration (Unified 118° Right-Wide Mount),
Recalibrated Door-Passenger ROI, RTOR Left Cross-Traffic Detection, and TriPanelRecorder 3-Cam HUD.
No CARLA server required.
"""
import ast
import json
import os
import pathlib
import sys
import types
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from carla_bridge import collect_native_kinematic as CK
from carla_bridge import quad_cam as QC
from carla_bridge import tri_panel_recorder as TPR
from road_vision.perception import dl_detector
from road_vision.perception import side_vision as SV


# ---------------------------------------------------------------------------
# Fake CARLA helpers (zero CARLA dependency)
# ---------------------------------------------------------------------------

class _FakeBP:
    def __init__(self, name="sensor.camera.rgb"):
        self.name = name
        self.attrs = {}

    def has_attribute(self, k):
        return True

    def set_attribute(self, k, v):
        self.attrs[k] = str(v)


class _FakeBPL:
    def find(self, name):
        return _FakeBP(name)

    def filter(self, pat):
        return [_FakeBP(pat)]


class _FakeCam:
    def __init__(self, bp, tf, attach_to=None):
        self.bp = bp
        self.tf = tf
        self.attach_to = attach_to
        self.cb = None
        self.stopped = False
        self.destroyed = False

    def listen(self, cb):
        self.cb = cb

    def stop(self):
        self.stopped = True

    def destroy(self):
        self.destroyed = True


class _FakeWorld:
    def __init__(self):
        self.spawned = []

    def get_blueprint_library(self):
        return _FakeBPL()

    def spawn_actor(self, bp, tf, attach_to=None):
        cam = _FakeCam(bp, tf, attach_to=attach_to)
        self.spawned.append(cam)
        return cam


class _FakeCarla:
    class Location:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x, self.y, self.z = float(x), float(y), float(z)

    class Rotation:
        def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
            self.pitch, self.yaw, self.roll = float(pitch), float(yaw), float(roll)

    class Transform:
        def __init__(self, location, rotation):
            self.location = location
            self.rotation = rotation


def _make_ego(half_y=1.25, half_x=3.5, half_z=1.35):
    return types.SimpleNamespace(
        bounding_box=types.SimpleNamespace(
            extent=types.SimpleNamespace(x=half_x, y=half_y, z=half_z),
            location=types.SimpleNamespace(x=0.0, y=0.0, z=half_z),
        )
    )


def _bgra_frame(w=480, h=270, bgr=(40, 90, 150), frame_id=1):
    arr = np.empty((h, w, 4), dtype=np.uint8)
    arr[:, :, 0] = bgr[0]
    arr[:, :, 1] = bgr[1]
    arr[:, :, 2] = bgr[2]
    arr[:, :, 3] = 255
    return types.SimpleNamespace(width=w, height=h, raw_data=arr.tobytes(), frame=frame_id)


# ---------------------------------------------------------------------------
# 1. Exact Mount Parity & 3-Camera Architecture (Zero "door" Sensor)
# ---------------------------------------------------------------------------

def test_unified_right_wide_mount_spec_and_lat_y_clamp():
    # Nominal Fuso Rosa half_y=1.25 -> lat_y = 1.70
    m1 = QC.right_wide_mount(1.25)
    assert m1 == dict(x=1.45, y=1.70, z=2.3, yaw=62.0, pitch=-15.0, fov=118, w=480, h=270)
    # Narrow vehicle half_y=1.0 -> clamped to min lat_y = 1.65
    m2 = QC.right_wide_mount(1.0)
    assert m2["y"] == pytest.approx(1.65)
    # Wide vehicle half_y=1.40 -> lat_y = 1.85
    m3 = QC.right_wide_mount(1.40)
    assert m3["y"] == pytest.approx(1.85)
    # Single source of truth shared with collect_native_kinematic.py
    assert CK.right_wide_mount is QC.right_wide_mount


def test_quad_cam_spawns_only_left_and_right_wide_no_door_sensor():
    world = _FakeWorld()
    ego = _make_ego(half_y=1.25)
    viewer = QC.QuadCamViewer(world, _FakeCarla, ego, show=False, include_rear=False)

    # Exactly 2 side sensors spawned (+ front in carla_run = 3 cameras total); ZERO "door" sensor!
    assert len(viewer.sensors) == 2
    assert len(world.spawned) == 2
    assert set(viewer.queues.keys()) == {"left", "right"}
    assert "door" not in viewer.queues
    assert "door" not in viewer._last

    left_cam, right_cam = world.spawned[0], world.spawned[1]
    assert left_cam.tf.rotation.yaw == pytest.approx(-95.0)
    assert left_cam.tf.location.y == pytest.approx(-1.70)

    # Exact unified 118-deg wide right mount
    assert (right_cam.tf.location.x, right_cam.tf.location.y, right_cam.tf.location.z) == pytest.approx((1.45, 1.70, 2.3))
    assert (right_cam.tf.rotation.yaw, right_cam.tf.rotation.pitch) == pytest.approx((62.0, -15.0))
    assert right_cam.bp.attrs["fov"] == "118"
    assert right_cam.bp.attrs["image_size_x"] == "480"
    assert right_cam.bp.attrs["image_size_y"] == "270"

    viewer.close()
    assert all(c.stopped and c.destroyed for c in world.spawned)


def test_get_right_door_aliases_cached_right_curb_frame(monkeypatch):
    world = _FakeWorld()
    viewer = QC.QuadCamViewer(world, _FakeCarla, _make_ego(1.25), show=False)
    left_cam, right_cam = world.spawned

    # Push a single frame on "right" and verify back-to-back get_right_door() / get_right_curb() return the SAME cached frame
    right_cam.cb(_bgra_frame(480, 270, bgr=(12, 34, 56)))
    f_door = viewer.get_right_door()
    f_curb = viewer.get_right_curb()
    assert f_door is not None and f_curb is not None
    assert f_door is f_curb
    assert f_door.shape == (270, 480, 3)
    assert tuple(int(c) for c in f_door[0, 0]) == (12, 34, 56)

    # Next tick pushes a fresh frame -> both update seamlessly
    right_cam.cb(_bgra_frame(480, 270, bgr=(99, 88, 77)))
    f_curb2 = viewer.get_right_curb()
    f_door2 = viewer.get_right_door()
    assert f_curb2 is f_door2
    assert tuple(int(c) for c in f_door2[0, 0]) == (99, 88, 77)

    # Headless fast-path polls left + right cleanly without touching "door"
    left_cam.cb(_bgra_frame(480, 270, bgr=(1, 2, 3)))
    monkeypatch.setenv("ROAD_FAST_HEADLESS", "1")
    monkeypatch.delenv("ROAD_RECORD_MP4", raising=False)
    assert viewer.step(np.zeros((360, 640, 3), dtype=np.uint8), v=5.0, steer_rad=0.0) is None
    assert "door" not in viewer._last
    assert viewer._last["left"] is not None and viewer._last["right"] is not None

    # Visual mode produces clean 3-camera layout (960x810: 960x540 front + 2x 480x270 left/right_wide)
    monkeypatch.delenv("ROAD_FAST_HEADLESS", raising=False)
    grid = viewer.step(
        np.zeros((360, 640, 3), dtype=np.uint8),
        v=0.0,
        steer_rad=0.0,
        wp_cmd="R",
        stop_state="DRIVE",
        dbg={"tl": {"col": "red", "lost": 0, "rtor_state": "HOLD_CROSS_VEH"}},
    )
    assert grid is not None and grid.shape == (810, 960, 3)
    viewer.close()


def test_collect_native_kinematic_exact_mount_parity_with_quad_cam(tmp_path, monkeypatch):
    """Verify collect_native_kinematic.collect() spawns the EXACT same right-wide mount as QuadCamViewer
    and writes identical parameters into meta.json['right_mount']."""
    spawned_collect = []

    class _FakeActor:
        def __init__(self, bp, tf, attach_to=None):
            self.bp, self.tf, self.attach_to = bp, tf, attach_to
            self.bounding_box = _make_ego(half_y=1.25).bounding_box
            self.cb = None

        def set_simulate_physics(self, flag):
            pass

        def set_transform(self, tf):
            self.tf = tf

        def listen(self, cb):
            self.cb = cb

        def stop(self):
            pass

    class _FakeCollectWorld:
        def __init__(self):
            self._frame = 0

        def get_settings(self):
            return types.SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)

        def apply_settings(self, s):
            pass

        def get_map(self):
            return types.SimpleNamespace(
                get_waypoint=lambda loc, project_to_road=True: types.SimpleNamespace(
                    transform=types.SimpleNamespace(location=types.SimpleNamespace(z=0.0))
                )
            )

        def get_blueprint_library(self):
            return _FakeBPL()

        def spawn_actor(self, bp, tf, attach_to=None):
            a = _FakeActor(bp, tf, attach_to=attach_to)
            spawned_collect.append(a)
            return a

        def tick(self):
            self._frame += 1
            for a in spawned_collect:
                if a.cb is not None:
                    w = int(a.bp.attrs.get("image_size_x", "640"))
                    h = int(a.bp.attrs.get("image_size_y", "360"))
                    a.cb(_bgra_frame(w, h, frame_id=self._frame))
            return self._frame

        def get_weather(self):
            return types.SimpleNamespace(
                cloudiness=10.0, precipitation=0.0, precipitation_deposits=0.0,
                sun_altitude_angle=45.0, sun_azimuth_angle=0.0, fog_density=2.0, wetness=0.0,
            )

    fake_world = _FakeCollectWorld()
    fake_carla_mod = types.SimpleNamespace(
        Client=lambda host, port: types.SimpleNamespace(
            set_timeout=lambda t: None,
            apply_batch=lambda cmds: None,
        ),
        Location=_FakeCarla.Location,
        Rotation=_FakeCarla.Rotation,
        Transform=_FakeCarla.Transform,
        command=types.SimpleNamespace(DestroyActor=lambda a: a),
    )
    monkeypatch.setitem(sys.modules, "carla", fake_carla_mod)
    monkeypatch.setattr(CK, "open_world", lambda client, args: fake_world)
    monkeypatch.setattr(CK, "apply_weather", lambda w, c, name: None)
    monkeypatch.setattr(CK, "apply_night_lighting", lambda w, c, actors=None: False)
    monkeypatch.setattr(CK.CR, "load_ppt", lambda path: ([(0.0, 0.0), (100.0, 0.0)], [], {}))
    monkeypatch.setattr(CK.CR, "choose_y_sign", lambda cmap, c, pts: (1.0, 0.0))
    monkeypatch.setattr(CK.CR, "loop_points", lambda pts, sgn, lead: ([(float(i), 0.0, 0.0) for i in range(120)], 0))
    monkeypatch.setattr(CK.CR, "stop_order", lambda path: ["stop1"])
    monkeypatch.setattr(CK.CR, "stop_route_s", lambda route, scfg, sgn, nl, order: [("stop1", 60.0)])

    out_dir = tmp_path / "kin_test"
    res = CK.collect(weather="ClearNoon", out_dir=str(out_dir), max_frames=2, settle_ticks=1)
    assert res["frames"] == 2

    # Compare spawned right camera in collect_native_kinematic vs QuadCamViewer
    qc_world = _FakeWorld()
    qc = QC.QuadCamViewer(qc_world, _FakeCarla, _make_ego(half_y=1.25), show=False)
    qc_right = qc_world.spawned[1]
    ck_right = spawned_collect[2]  # [0]=ego, [1]=front_cam, [2]=right_cam

    assert (ck_right.tf.location.x, ck_right.tf.location.y, ck_right.tf.location.z) == pytest.approx(
        (qc_right.tf.location.x, qc_right.tf.location.y, qc_right.tf.location.z)
    )
    assert (ck_right.tf.rotation.yaw, ck_right.tf.rotation.pitch) == pytest.approx(
        (qc_right.tf.rotation.yaw, qc_right.tf.rotation.pitch)
    )
    assert ck_right.bp.attrs["fov"] == qc_right.bp.attrs["fov"] == "118"
    assert ck_right.bp.attrs["image_size_x"] == qc_right.bp.attrs["image_size_x"] == "480"
    assert ck_right.bp.attrs["image_size_y"] == qc_right.bp.attrs["image_size_y"] == "270"

    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["right_mount"] == dict(x=1.45, y=1.7, z=2.3, yaw=62.0, pitch=-15.0, fov=118, w=480, h=270)
    qc.close()


# ---------------------------------------------------------------------------
# 2. Door Passenger ROI Detection (118-deg Unified Right-Wide Camera)
# ---------------------------------------------------------------------------

def test_detect_door_passengers_118deg_roi_accepts_boarding_and_rejects_far_bystanders(monkeypatch):
    img_day = np.full((270, 480, 3), 125, dtype=np.uint8)
    raw_dets = [
        # ACCEPTED: real CARLA wait_sidewalk passenger (cx=0.48, yb=0.76, hf=0.33)
        (dl_detector.PERSON, 0.82, (216, 116, 26, 90)),
        # ACCEPTED: real CARLA step_curb/door passenger (cx=0.38, yb=0.99, hf=0.51)
        (dl_detector.PERSON, 0.91, (159, 127, 43, 139)),
        # ACCEPTED: close front-door bottom-left boarding corner (cx=0.11, yb=1.00, hf=0.41)
        (dl_detector.PERSON, 0.80, (12, 160, 80, 110)),
        # ACCEPTED: bottom-edge door-step clipped passenger (yb=1.00, hf=0.14)
        (dl_detector.PERSON, 0.78, (160, 232, 34, 38)),
        # ACCEPTED: passenger slightly behind door (cx=0.79, yb=0.98, hf=0.22)
        (dl_detector.PERSON, 0.76, (364, 205, 30, 60)),
        # REJECTED: far pedestrian ahead down the road in left 20% of 118-deg frame (cx=0.15, yb=0.56 < 0.82)
        (dl_detector.PERSON, 0.85, (56, 82, 32, 70)),
        # REJECTED: real CARLA stop8 empty-shelter side-poster FP (cx=0.53, yb=0.64 < 0.66, hf=0.22)
        (dl_detector.PERSON, 0.57, (242, 113, 25, 60)),
        # REJECTED: real CARLA ClearNight stop5 lamp-post FP (cx=0.91, yb=0.55 < 0.66, hf=0.14)
        (dl_detector.PERSON, 0.74, (430, 109, 15, 39)),
    ]
    monkeypatch.setattr(dl_detector, "yolo_raw", lambda im, conf=None, size=None, classes=None: raw_dets)

    present, boxes = SV.detect_door_passengers(img_day)
    assert present is True
    assert len(boxes) == 5
    assert any(b["cx"] < SV.DOOR_X_MIN for b in boxes)  # bottom-left front-door corner accepted!
    assert any(b["clipped"] for b in boxes)

    # Dark-night 384x640 rescue fallback: when 192x320 misses on dark night frame, 384x640 rescues cleanly!
    img_night = np.full((270, 480, 3), 24, dtype=np.uint8)
    calls = []

    def _night_yolo(im, conf=None, size=None, classes=None):
        calls.append(size)
        if size == "384x640":
            return [(dl_detector.PERSON, 0.87, (215, 128, 27, 78))]
        return []

    monkeypatch.setattr(dl_detector, "has_model", lambda sz: sz in ("192x320", "384x640"))
    monkeypatch.setattr(dl_detector, "yolo_raw", _night_yolo)
    on_n, boxes_n = SV.detect_door_passengers(img_night, size="192x320")
    assert on_n is True and len(boxes_n) == 1
    assert calls == ["192x320", "384x640"]

    # Daytime frame with 0 detections does NOT invoke 384x640 fallback (0 ms overhead!)
    calls.clear()
    on_d, boxes_d = SV.detect_door_passengers(img_day, size="192x320")
    assert on_d is False and boxes_d == []
    assert calls == ["192x320"]

    # Very-dark rain frame (<45 luma): if raw 384x640 misses, gamma-lifted 384x640 rescues cleanly!
    img_dark_rain = np.full((270, 480, 3), 28, dtype=np.uint8)
    lumas_seen = []

    def _gamma_yolo(im, conf=None, size=None, classes=None):
        lumas_seen.append((size, round(float(im.mean()), 1)))
        if size == "384x640" and float(im.mean()) > 45.0:
            return [(dl_detector.PERSON, 0.42, (165, 130, 40, 120))]
        return []

    monkeypatch.setattr(dl_detector, "yolo_raw", _gamma_yolo)
    on_g, boxes_g = SV.detect_door_passengers(img_dark_rain, size="192x320")
    assert on_g is True and len(boxes_g) == 1
    assert lumas_seen[0][0] == "192x320" and lumas_seen[1][0] == "384x640" and lumas_seen[2][1] > 45.0

    # Empty / None safety
    assert SV.detect_door_passengers(None) == (False, [])
    assert SV.detect_door_passengers(np.empty((0, 0, 3), dtype=np.uint8)) == (False, [])


# ---------------------------------------------------------------------------
# 3. Left Passing Vehicles (Dwell) & RTOR Left Cross-Traffic Detection
# ---------------------------------------------------------------------------

def test_detect_left_rtor_cross_traffic_accepts_approaching_and_clipped_rejects_behind_and_far(monkeypatch):
    img = np.zeros((270, 480, 3), dtype=np.uint8)
    raw_dets = [
        # ACCEPTED: approaching cross-street car ~16m left (cx=0.69, yb=0.44, wf=0.10, hf=0.10)
        (2, 0.78, (308, 92, 48, 27)),
        # ACCEPTED: approaching cross-street car ~10m left (cx=0.80, yb=0.55, wf=0.21, hf=0.18)
        (2, 0.88, (334, 99, 100, 49)),
        # ACCEPTED: close cross-street car entering intersection, right-edge clipped (x2=1.00, wf=0.075, hf=0.42, yb=0.81)
        (2, 0.84, (444, 106, 36, 113)),
        # REJECTED: car BEHIND ego bus (cx=0.11 < 0.52) — not cross traffic!
        (2, 0.90, (0, 99, 106, 55)),
        # REJECTED: car STOPPED BESIDE ego in adjacent same-direction left lane (x1=0.18 < 0.45, wf=0.82)
        (2, 0.92, (86, 150, 394, 120)),
        # REJECTED: car STOPPED in 2nd same-direction left lane beside ego (x1=0.32 < 0.45, cx=0.55)
        (2, 0.86, (154, 115, 216, 86)),
        # REJECTED: far cross-street car ~40m left (cx=0.61, yb=0.35 < 0.39, wf=0.032, hf=0.037)
        (2, 0.72, (286, 86, 15, 10)),
    ]
    seen_conf = {}

    def _fake_yolo(im, conf=None, size=None, classes=None):
        seen_conf["conf"] = conf
        return raw_dets

    monkeypatch.setattr(dl_detector, "yolo_raw", _fake_yolo)

    present, boxes = SV.detect_left_passing_vehicles(img, mode="rtor")
    assert present is True
    assert seen_conf["conf"] == pytest.approx(SV.RTOR_LEFT_CONF_DEFAULT)
    assert len(boxes) == 3
    # Sorted closest-first (dist_est_m ascending)
    dists = [b["dist_est_m"] for b in boxes]
    assert dists == sorted(dists)
    assert boxes[0]["edge_clipped"] is True and boxes[0]["zone"] == "cross_near"
    assert boxes[-1]["zone"] == "cross_approach"
    # Rich API fields present for control-arch & HUD
    for b in boxes:
        for k in ("box", "score", "cls", "cx", "yb", "wf", "hf", "dist_est_m", "zone", "edge_clipped"):
            assert k in b

    # Structured dict wrapper matches tuple API
    res = SV.detect_rtor_left_cross_traffic(img)
    assert res["cross_veh"] is True
    assert res["count"] == 3
    assert res["min_dist_m"] == boxes[0]["dist_est_m"]
    assert res["mode"] == "rtor"

    # Dwell mode (default) still uses conf=0.32 and detects large adjacent passing cars (including behind-ego adjacent lane)
    present_d, boxes_d = SV.detect_left_passing_vehicles(img)
    assert present_d is True
    assert seen_conf["conf"] == pytest.approx(0.32)
    assert all(b["zone"] == "adjacent_left" for b in boxes_d)


def test_left_dwell_left_edge_clip_dark_night_fallback_and_pre_depart_cadence(monkeypatch):
    """HardRainNight S5 stop3 regression guard:
    1) Left-edge clipped passing car entering from behind (x1<=0.06, wf=0.08, hf=0.30, yb=1.00) is detected in dwell mode.
    2) Dark night/rain frame (<65 luma) automatically rescues via 384x640 when 192x320 returns 0; daytime skips fallback.
    3) DwellSideMonitor doubles sampling cadence in the final 0.60s before dwell_s so fast passing cars aren't strided over."""
    img_dark = np.full((270, 480, 3), 30, dtype=np.uint8)
    img_day = np.full((270, 480, 3), 130, dtype=np.uint8)
    monkeypatch.setattr(dl_detector, "has_model", lambda sz: sz in ("192x320", "384x640"))

    calls = []

    def _dark_left_yolo(im, conf=None, size=None, classes=None):
        calls.append((size, round(float(conf), 2)))
        if size == "384x640":
            # Left-edge clipped Tesla passing from behind at stop3 (u=[0.00, 0.08], yb=1.00, hf=0.30)
            return [(2, 0.55, (0, 189, 38, 81))]
        return []

    monkeypatch.setattr(dl_detector, "yolo_raw", _dark_left_yolo)
    on_dark, boxes_dark = SV.detect_left_passing_vehicles(img_dark, size="192x320", mode="dwell")
    assert on_dark is True and len(boxes_dark) == 1 and boxes_dark[0]["edge_clipped"] is True
    assert calls == [("192x320", 0.32), ("384x640", SV.LEFT_NIGHT_DWELL_CONF)]

    # Daytime empty left frame does NOT run 384x640 fallback (0 ms daytime overhead)
    calls.clear()
    on_day, boxes_day = SV.detect_left_passing_vehicles(img_day, size="192x320", mode="dwell")
    assert on_day is False and boxes_day == []
    assert calls == [("192x320", 0.32)]

    # DwellSideMonitor with every=4 catches passing car on tick k=2 during final 0.60s before dwell_s=3.0!
    state = {"left": []}
    monkeypatch.setattr(
        dl_detector, "yolo_raw",
        lambda im, conf=None, size=None, classes=None: state["left"] if dl_detector.VEHICLES == classes else [],
    )
    mon = SV.DwellSideMonitor(every=4, clear_s=0.5, max_extra_s=2.5)
    mon.step(img_day, img_day, dt=0.05, t_still=2.50, dwell_s=3.0)   # k=0 -> polled (empty)
    mon.step(img_day, img_day, dt=0.05, t_still=2.55, dwell_s=3.0)   # k=1 -> skipped
    state["left"] = [(2, 0.72, (0, 180, 50, 90))]                    # passing car enters right before departure!
    veto, info = mon.step(img_day, img_day, dt=0.05, t_still=2.60, dwell_s=3.0)  # k=2 -> polled (eff_every=2)!
    assert veto is True and info["veto_reason"] == "left_veh"


def test_left_cross_traffic_monitor_hysteresis_and_deadlock_cap(monkeypatch):
    img = np.zeros((270, 480, 3), dtype=np.uint8)
    state = {"raw": [(2, 0.85, (334, 99, 100, 49))]}
    monkeypatch.setattr(dl_detector, "yolo_raw", lambda im, conf=None, size=None, classes=None: state["raw"])

    mon = SV.LeftCrossTrafficMonitor(every=1, clear_s=0.5, max_hold_s=2.0)

    # 1. Approaching cross vehicle detected -> HOLD_CROSS_VEH
    hold, info = mon.step(img, dt=0.1)
    assert hold is True and info["reason"] == "left_cross_veh" and info["count"] == 1 and info["min_dist_m"] is not None

    # 2. Vehicle clears -> hysteresis holds during clear_s (flicker immunity) then releases cleanly
    state["raw"] = []
    for _ in range(4):
        hold, info = mon.step(img, dt=0.1)
        assert hold is True
    hold, info = mon.step(img, dt=0.15)
    assert hold is False and info["reason"] is None

    # 3. Reset + static car on left -> anti-deadlock max_hold_s releases safely
    mon.reset()
    state["raw"] = [(2, 0.85, (334, 99, 100, 49))]
    for _ in range(19):
        hold, _ = mon.step(img, dt=0.1)
        assert hold is True
    hold, info = mon.step(img, dt=0.15)
    assert hold is False and info["capped"] is True

    # 4. None image never crashes or deadlocks
    assert mon.step(None, dt=0.1)[0] is False


# ---------------------------------------------------------------------------
# 4. TriPanelRecorder 3-Camera PiP (APPROACH + DWELL + HOLD_CROSS_VEH) & HUD
# ---------------------------------------------------------------------------

def test_tri_panel_recorder_uses_unified_right_wide_pip_for_approach_and_dwell_and_left_for_rtor():
    front = np.zeros((360, 640, 3), dtype=np.uint8)
    r_wide = np.full((270, 480, 3), (20, 80, 40), dtype=np.uint8)
    l_side = np.full((270, 480, 3), (80, 30, 20), dtype=np.uint8)

    # Directly verify render_front_panel_960x540 across APPROACH, DWELL, and all 2026 Korean RTOR states
    for stop_st, pip_k, pip_b, tl_inf in [
        ("APPROACH", "curb", r_wide, {"col": "green", "lost": 0}),
        ("DWELL", "door", r_wide, {"col": "green", "lost": 0}),
        ("DRIVE", "left", l_side, {"col": "red", "lost": 0, "ped_col": "red", "rtor_state": "PAUSE_PED_RED", "rtor_pause_s": 1.2}),
        ("DRIVE", "left", l_side, {"col": "red", "lost": 0, "ped_col": "red", "rtor_state": "HOLD_CROSS_VEH"}),
        ("DRIVE", "curb", None, {"col": "red", "lost": 0, "ped_col": "red", "rtor_state": "GO_AFTER_PAUSE"}),
        ("DRIVE", "curb", None, {"col": "red", "lost": 0, "rtor_state": "PAUSE_3S", "rtor_pause_s": 2.6}),
        ("DRIVE", "curb", None, {"col": "red", "lost": 0, "rtor_state": "HOLD_PED"}),
        ("DRIVE", "curb", None, {"col": "red", "lost": 0, "rtor_state": "GO_AFTER_3S"}),
    ]:
        out = TPR.render_front_panel_960x540(
            front,
            tl_info=tl_inf,
            stop_right_det={"dist_m": 6.2, "conf": 0.98} if stop_st == "APPROACH" else None,
            v=0.0 if stop_st != "APPROACH" else 3.5,
            steer_rad=0.05,
            wp_cmd="R" if tl_inf.get("rtor_state") else "S",
            stop_state=stop_st,
            aux_seg_on=1,
            pip_bgr=pip_b,
            pip_label=f"TEST {pip_k}",
            pip_boxes=({"box": (180, 120, 60, 110), "score": 0.9},) if (pip_k != "curb" and tl_inf.get("rtor_state") != "PAUSE_PED_RED") else (),
            pip_kind=pip_k,
        )
        assert out.shape == (540, 960, 3)
        # Also verify quad_cam draw_front_overlay renders every 2026 RTOR state cleanly in pure ASCII
        q_ov = QC.draw_front_overlay(front, dbg={"tl": tl_inf}, v=0.0, steer_rad=0.0, wp_cmd="R", stop_state=stop_st)
        assert q_ov.shape == (360, 640, 3)

    # Verify TriPanelRecorder.step() job routing with a 3-cam QuadCamViewer (NO "door" key in _last!)
    qcam_3cam = types.SimpleNamespace(_last={"right": r_wide, "left": l_side})
    rec = object.__new__(TPR.TriPanelRecorder)
    rec._chase_q = types.SimpleNamespace(empty=lambda: True)
    rec._chase_last = np.zeros((540, 960, 3), dtype=np.uint8)
    rec._tick = 0
    rec.stride = 1
    rec._frame_idx = 0
    rec.fps = 10
    rec._scen_cache = None
    rec._sync_frames = []
    captured = []
    rec._enc_q = types.SimpleNamespace(put=lambda job, timeout=None: captured.append(job))

    # Case A: APPROACH (even without bs_r yet) -> unified right wide PiP
    rec.step(None, t=1.0, v=4.0, stop_state="APPROACH", dbg={}, front_bgr=front, qcam=qcam_3cam)
    assert captured[-1]["pip_bgr"] is not None
    assert captured[-1]["pip_kind"] == "curb"
    assert "RIGHT WIDE" in captured[-1]["pip_label"]
    assert captured[-1]["pip_label"].isascii()

    # Case B: DWELL -> SAME unified right wide PiP (no "door" key!) with boarding boxes
    rec.step(
        None, t=2.0, v=0.0, stop_state="DWELL",
        dbg={"side_vision": {"pax_boxes": [{"box": (180, 120, 60, 110), "score": 0.88}]}},
        front_bgr=front, qcam=qcam_3cam,
    )
    assert captured[-1]["pip_bgr"] is not None
    assert captured[-1]["pip_kind"] == "door"
    assert "RIGHT WIDE" in captured[-1]["pip_label"]
    assert captured[-1]["pip_label"].isascii()
    assert len(captured[-1]["pip_boxes"]) == 1

    # Case C: RTOR HOLD_CROSS_VEH -> LEFT camera PiP showing cross-traffic vehicles
    rec.step(
        None, t=3.0, v=0.0, stop_state="DRIVE", wp_cmd="R",
        dbg={"tl": {"col": "red", "lost": 0, "rtor_state": "HOLD_CROSS_VEH"},
             "rtor_cross_boxes": [{"box": (334, 99, 100, 49), "score": 0.85}]},
        front_bgr=front, qcam=qcam_3cam,
    )
    assert captured[-1]["pip_bgr"] is not None
    assert captured[-1]["pip_kind"] == "left"
    assert "LEFT CAM" in captured[-1]["pip_label"]
    assert captured[-1]["pip_label"].isascii()
    assert len(captured[-1]["pip_boxes"]) == 1

    # Case D: 2026 Korean RTOR PAUSE_PED_RED (>=0.9s) -> LEFT camera RTOR SCAN PiP (pure ASCII) + GO_AFTER_PAUSE chase pill
    rec.step(
        None, t=4.0, v=0.0, stop_state="DRIVE", wp_cmd="R",
        dbg={"tl": {"col": "red", "lost": 0, "ped_col": "red", "rtor_state": "PAUSE_PED_RED", "rtor_pause_s": 1.1}},
        front_bgr=front, qcam=qcam_3cam,
    )
    assert captured[-1]["pip_bgr"] is not None
    assert captured[-1]["pip_kind"] == "left"
    assert captured[-1]["pip_label"] == "LEFT CAM | RTOR SCAN"
    assert captured[-1]["pip_label"].isascii()

    rec.step(
        None, t=5.0, v=2.0, stop_state="DRIVE", wp_cmd="R",
        dbg={"tl": {"col": "red", "lost": 0, "ped_col": "red", "rtor_state": "GO_AFTER_PAUSE", "rtor_pause_s": 1.6}},
        front_bgr=front, qcam=qcam_3cam,
    )
    assert captured[-1]["pip_bgr"] is None

    # Also verify PIL chase HUD + 3-CAM middle strip rendering for PAUSE_PED_RED, GO_AFTER_PAUSE, HOLD_CROSS_VEH, and DWELL
    rec.weather = "ClearNoon"
    rec.real_signals = True
    rec._f_hdr = TPR._load_font(16, bold=True)
    rec._f_sub = TPR._load_font(14, bold=True)
    rec._f_sm = TPR._load_font(12, bold=False)
    rec._f_badge = TPR._load_font(12, bold=True)
    rec._f_badge_sm = TPR._load_font(11, bold=False)
    for job_chk in captured[-4:]:
        top_out, mid_out = rec._render_top_and_mid(job_chk)
        assert top_out.shape == (TPR.TriPanelRecorder.TOP_H, 960, 3)
        assert mid_out.shape == (TPR.TriPanelRecorder.MID_H, 960, 3)


# ---------------------------------------------------------------------------
# 5. R1 Pure-Vision Invariant on side_vision.py
# ---------------------------------------------------------------------------

def test_side_vision_r1_pure_vision_ast():
    src = (ROOT / "road_vision" / "perception" / "side_vision.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    forbidden_mods = {"sim", "eval", "carla"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_mods
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert (node.module or "").split(".")[0] not in forbidden_mods
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("eval", "exec")


def test_opencv_hud_strings_are_strictly_ascii():
    """Hershey fonts in cv2.putText only render 7-bit ASCII cleanly (no garbled deg/middot glyphs)."""
    for rel in ("carla_bridge/quad_cam.py", "carla_bridge/tri_panel_recorder.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
                fn = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
                if fn in ("putText", "_draw_pill_label", "_tile"):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            assert arg.value.isascii(), f"{rel}:{node.lineno} non-ASCII cv2 text: {arg.value!r}"
        # Also verify rt_map literal values in both files stay strictly 7-bit ASCII
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "rt_map" for t in node.targets):
                for sub in ast.walk(node.value):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                        assert sub.value.isascii(), f"{rel}:{sub.lineno} non-ASCII rt_map text: {sub.value!r}"

