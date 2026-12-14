"""Unit tests for road_vision/carla_bridge/live_control.py using fake_carla (no real CARLA needed).

Covers:
- All 9 weather presets + custom sliders + low_reflection_rain iGPU clamping
- Automatic night streetlights (LightGroup.Street) + ego/NPC headlights (LowBeam | Position)
- Exact 2-tick walker AI controller startup state machine (and never calling world.tick())
- Safe spawn clear_m >= 35m enforcement for vehicles and walkers + 4-wheel blueprint filtering
- Full actor tracking, dynamic_actors(), has_hazard(), reset, and cleanup()
- Safe JSON-DSL event injection (whitelist, route snap, min ahead clamp, TL auto-unfreeze)
- Live FSD telemetry HUD extraction (TL, wp_b, speed, steer, jerk, stop_state, FPS)
- Static AST security check: ZERO eval()/exec() and ZERO world.tick() calls
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys
import types
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carla_bridge.live_control import (
    LiveControlServer,
    LOW_REFLECTION_MAX_PUDDLES,
    LOW_REFLECTION_MAX_WETNESS,
    MIN_CLEAR_M,
    STOP3_CENTER_XY,
    STOP3_CORRIDOR_XY,
    STOP3_SPAWN_CLEAR_M,
    WEATHER_PRESETS,
    apply_night_lighting,
)
from tests import fake_carla as FC


class _FakeLightGroup:
    NONE = 0
    Street = 1
    Building = 2


class _FakeVehicleLightState:
    NONE = 0
    Position = 1
    LowBeam = 2
    HighBeam = 4

    def __init__(self, bits: int):
        self.bits = int(bits)

    def __int__(self):
        return self.bits

    def __eq__(self, other):
        return int(self) == int(other)


class _FakeLightManager:
    def __init__(self):
        self.street_lights = ["st_light_1", "st_light_2", "st_light_3"]
        self.on_calls = []
        self.off_calls = []
        self.is_on = False

    def get_all_lights(self, group=None):
        if group == _FakeLightGroup.Street:
            return list(self.street_lights)
        return list(self.street_lights) + ["other_light"]

    def turn_on(self, lights):
        self.on_calls.append(list(lights))
        self.is_on = True

    def turn_off(self, lights):
        self.off_calls.append(list(lights))
        self.is_on = False


class _FakeBP(FC.BP):
    def __init__(self, bp_id: str, wheels: int | None = 4):
        super().__init__(bp_id)
        self._wheels = wheels

    def has_attribute(self, k):
        if k == "number_of_wheels":
            return self._wheels is not None
        return True

    def get_attribute(self, k):
        if k == "number_of_wheels":
            return types.SimpleNamespace(as_int=lambda: self._wheels)
        return self.attrs.get(k, "")


class _FakeLibrary:
    def __init__(self):
        self._bps = {
            "vehicle.audi.a2": _FakeBP("vehicle.audi.a2", wheels=4),
            "vehicle.tesla.model3": _FakeBP("vehicle.tesla.model3", wheels=4),
            "vehicle.yamaha.yzf": _FakeBP("vehicle.yamaha.yzf", wheels=2),
            "walker.pedestrian.0001": _FakeBP("walker.pedestrian.0001", wheels=None),
            "walker.pedestrian.0002": _FakeBP("walker.pedestrian.0002", wheels=None),
            "controller.ai.walker": _FakeBP("controller.ai.walker", wheels=None),
        }

    def find(self, name):
        return self._bps.get(name, _FakeBP(name, wheels=4))

    def filter(self, pattern):
        prefix = pattern.replace("*", "")
        return [bp for bid, bp in self._bps.items() if bid.startswith(prefix)]


class _FakeActor(FC.Actor):
    def __init__(self, world, type_id, tf, parent=None):
        super().__init__(world, type_id, tf, parent=parent)
        self.autopilot = False
        self.tm_port = None
        self.light_state = _FakeVehicleLightState.NONE
        self.started = False
        self.stopped = False
        self.target_loc = None
        self.max_speed = None
        self.frozen = False
        self.tl_state = None

    def set_autopilot(self, enabled, tm_port=8000):
        self.autopilot = bool(enabled)
        self.tm_port = tm_port

    def set_light_state(self, state):
        self.light_state = state

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True
        super().stop()

    def go_to_location(self, loc):
        self.target_loc = loc

    def set_max_speed(self, spd):
        self.max_speed = float(spd)

    def freeze(self, flag):
        self.frozen = bool(flag)

    def set_state(self, st):
        self.tl_state = st


class _FakeMap(FC.Map):
    def __init__(self, spawn_xs):
        self._spawn_points = [FC.Transform(FC.Location(x, y, 0.0)) for x, y in spawn_xs]

    def get_spawn_points(self):
        return list(self._spawn_points)


class _FakeWorld(FC.World):
    def __init__(self, spawn_xy=None, nav_xy=None):
        super().__init__()
        self.map = _FakeMap(
            spawn_xy
            if spawn_xy is not None
            else [
                (10.0, 0.0),    # near ego (unsafe)
                (25.0, 0.0),    # inside 35m of ego/forward route (unsafe)
                (50.0, 0.0),    # inside 35m of forward route +30/+45/+60 (unsafe)
                (150.0, 0.0),   # safe
                (220.0, 5.0),   # safe
                (300.0, -5.0),  # safe
                (380.0, 0.0),   # safe
                (450.0, 10.0),  # safe
            ]
        )
        self._lib = _FakeLibrary()
        self._lm = _FakeLightManager()
        self.weather_history = []
        self.current_weather = None
        self.ped_seed = None
        self.cross_factor = None
        self.tick_calls = 0
        self._nav_xy = list(
            nav_xy
            if nav_xy is not None
            else [
                (12.0, 2.0),    # unsafe (near ego)
                (30.0, 2.0),    # unsafe (near forward route)
                (140.0, 8.0),   # safe
                (190.0, -8.0),  # safe
                (260.0, 6.0),   # safe
                (320.0, -6.0),  # safe
                (400.0, 4.0),   # safe
                (460.0, -4.0),  # safe
            ]
        )
        self._nav_idx = 0
        self._tls = [_FakeActor(self, "traffic.traffic_light", FC.Transform(FC.Location(80.0, 4.0, 0.0)))]

    def get_blueprint_library(self):
        return self._lib

    def get_lightmanager(self):
        return self._lm

    def set_weather(self, wp):
        self.current_weather = wp
        self.weather_history.append(wp)

    def set_pedestrians_seed(self, seed):
        self.ped_seed = seed

    def set_pedestrians_cross_factor(self, cf):
        self.cross_factor = cf

    def get_random_location_from_navigation(self):
        if not self._nav_xy:
            return None
        x, y = self._nav_xy[self._nav_idx % len(self._nav_xy)]
        self._nav_idx += 1
        return FC.Location(x, y, 0.0)

    def spawn_actor(self, bp, tf, attach_to=None):
        a = _FakeActor(self, bp.id, tf, parent=attach_to)
        a.bp_attrs = dict(bp.attrs)
        self.actors.append(a)
        return a

    try_spawn_actor = spawn_actor

    def get_actors(self):
        all_actors = list(self.actors) + list(self._tls)

        def _filter(pattern):
            prefix = pattern.replace("*", "")
            return [a for a in all_actors if a.type_id.startswith(prefix)]

        return types.SimpleNamespace(filter=_filter)

    def tick(self, seconds=0.0):
        self.tick_calls += 1
        return super().tick(seconds)


class _FakeClient(FC.Client):
    def __init__(self, world):
        self.world = world
        self.destroyed_batches = []
        self._tm = FC.TrafficManager(8000)

    def get_trafficmanager(self, port=8000):
        return self._tm

    def apply_batch(self, cmds):
        self.destroyed_batches.append(list(cmds))
        for op, actor in cmds:
            if op == "destroy" and hasattr(actor, "destroy"):
                actor.destroy()


class _FakeRoute:
    def pose(self, s_m, d_m=0.0):
        # Straight east lane along y=0; d_m positive is left (-y in CARLA)
        return float(s_m), -float(d_m), 0.0

    def project(self, x, y, hint=0):
        return float(x), -float(y), 0


def _fake_carla_ns():
    return types.SimpleNamespace(
        Location=FC.Location,
        Rotation=FC.Rotation,
        Transform=FC.Transform,
        WeatherParameters=FC.WeatherParameters,
        LightGroup=_FakeLightGroup,
        VehicleLightState=_FakeVehicleLightState,
        TrafficLightState=FC.TrafficLightState,
        command=FC.command,
    )


def _http_json(port: int, path: str, method: str = "GET", payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
    with urlopen(req, timeout=3) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


@pytest.fixture
def env_setup():
    carla = _fake_carla_ns()
    world = _FakeWorld()
    client = _FakeClient(world)
    ego = world.spawn_actor(_FakeBP("vehicle.mitsubishi.fusorosa"), FC.Transform(FC.Location(0.0, 0.0, 0.0)))
    route = _FakeRoute()
    srv = LiveControlServer(port=0, log=lambda *_: None)
    try:
        yield srv, client, world, carla, ego, route
    finally:
        srv.cleanup(client=client, world=world, carla=carla, close_server=True)


def test_weather_presets_sliders_low_reflection_and_night_lights(env_setup):
    srv, client, world, carla, ego, route = env_setup

    # 1. All 9 presets accepted and applied
    for preset in (
        "ClearNoon",
        "CloudyNoon",
        "WetNoon",
        "SoftRainNoon",
        "MidRainyNoon",
        "HardRainNoon",
        "ClearSunset",
        "ClearNight",
        "HardRainNight",
    ):
        code, res = _http_json(srv.port, "/api/env/weather", "POST", {"preset": preset})
        assert code == 202 and res["ok"] is True
        srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
        _, st = _http_json(srv.port, "/api/live/status")
        assert st["weather"]["preset"] == preset

    # HardRainNight should have activated night streetlights + ego headlights
    assert world._lm.is_on is True
    assert world._lm.on_calls[-1] == world._lm.street_lights
    assert int(ego.light_state) == (_FakeVehicleLightState.LowBeam | _FakeVehicleLightState.Position)

    # 2. low_reflection_rain clamps puddles <= 20 and wetness <= 30
    code, _ = _http_json(
        srv.port,
        "/api/env/weather",
        "POST",
        {"preset": "HardRainNoon", "low_reflection_rain": True},
    )
    assert code == 202
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert world.current_weather.precipitation_deposits <= LOW_REFLECTION_MAX_PUDDLES
    assert world.current_weather.wetness <= LOW_REFLECTION_MAX_WETNESS
    # Returning to daytime turns lights OFF
    assert world._lm.is_on is False
    assert int(ego.light_state) == _FakeVehicleLightState.NONE

    # 3. Custom sliders with aliases work
    code, _ = _http_json(
        srv.port,
        "/api/env/weather",
        "POST",
        {"rain": 75, "wetness": 55, "puddles": 40, "fog": 35, "sun_altitude": -15, "low_reflection_rain": False},
    )
    assert code == 202
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert world.current_weather.precipitation == 75.0
    assert world.current_weather.wetness == 55.0
    assert world.current_weather.precipitation_deposits == 40.0
    assert world.current_weather.fog_density == 35.0
    assert world.current_weather.sun_altitude_angle == -15.0
    assert world._lm.is_on is True
    assert int(ego.light_state) == (_FakeVehicleLightState.LowBeam | _FakeVehicleLightState.Position)


def test_two_tick_walker_ai_startup_state_machine_and_scale_down(env_setup):
    srv, client, world, carla, ego, route = env_setup

    code, res = _http_json(
        srv.port,
        "/api/env/walkers",
        "POST",
        {"count": 4, "seed": 11, "cross_factor": 0.35, "clear_m": 10.0},  # clear_m must clamp to >= 35m!
    )
    assert code == 202
    assert res["spec"]["clear_m"] >= MIN_CLEAR_M

    # Tick 1: walkers spawned ONLY, controllers NOT attached yet, live_control NEVER calls world.tick()
    out1 = srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert world.tick_calls == 0
    assert out1["dynamic_walkers"] == 4
    assert out1["walkers_pending_attach"] == 4
    assert out1["walkers_pending_start"] == 0
    assert len(srv._controllers) == 0

    # Every spawned walker must respect clear_m >= 35m from ego (0,0) and forward route (+15..+60)
    for w in srv._walkers:
        loc = w.get_location()
        for px in (0.0, 15.0, 30.0, 45.0, 60.0):
            assert math.hypot(loc.x - px, loc.y) >= MIN_CLEAR_M

    # Tick 2: controllers attached, NOT started yet
    out2 = srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert world.tick_calls == 0
    assert out2["walkers_pending_attach"] == 0
    assert out2["walkers_pending_start"] == 4
    assert len(srv._controllers) == 4
    assert all(not c.started for c in srv._controllers)

    # Tick 3: controllers started, cross_factor set, destination assigned, speed in [1.0, 1.6]
    out3 = srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert world.tick_calls == 0
    assert out3["walkers_pending_attach"] == 0
    assert out3["walkers_pending_start"] == 0
    assert world.cross_factor == 0.35
    assert all(c.started and c.target_loc is not None and 1.0 <= c.max_speed <= 1.6 for c in srv._controllers)

    # dynamic_actors() must include walkers but NEVER walker controllers
    dyn = srv.dynamic_actors()
    assert len(dyn) == 4
    assert all(a.type_id.startswith("walker.pedestrian.") for a in dyn)

    # Scale down 4 -> 1: stops & destroys 3 controllers and 3 walkers
    old_ctrls = list(srv._controllers)
    _http_json(srv.port, "/api/env/walkers", "POST", {"count": 1})
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert len(srv._walkers) == 1
    assert len(srv._controllers) == 1
    assert sum(1 for c in old_ctrls if c.stopped) == 3


def test_vehicle_spawn_clear_m_4wheel_filter_night_lights_and_hazard(env_setup):
    srv, client, world, carla, ego, route = env_setup

    # Turn on night mode first so newly spawned NPC vehicles inherit headlights ON
    _http_json(srv.port, "/api/env/weather", "POST", {"preset": "ClearNight"})
    _http_json(srv.port, "/api/env/vehicles", "POST", {"count": 3, "seed": 99, "clear_m": 5.0})
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)

    assert len(srv._vehicles) == 3
    for v in srv._vehicles:
        assert v.autopilot is True
        assert v.type_id != "vehicle.yamaha.yzf"  # 2-wheel excluded!
        assert int(v.light_state) == (_FakeVehicleLightState.LowBeam | _FakeVehicleLightState.Position)
        loc = v.get_location()
        for px in (0.0, 15.0, 30.0, 45.0, 60.0):
            assert math.hypot(loc.x - px, loc.y) >= MIN_CLEAR_M

    # Move one dynamic vehicle 20m ahead of ego and verify has_hazard() detects lead + stopped occ
    srv._vehicles[0].set_transform(FC.Transform(FC.Location(20.0, 0.0, 0.0)))
    lead_haz, ped_haz, occ_haz = srv.has_hazard(ego)
    assert lead_haz is True
    assert occ_haz is True
    assert ped_haz is False


def test_reset_and_cleanup_destroy_all_tracked_actors(env_setup):
    srv, client, world, carla, ego, route = env_setup

    _http_json(srv.port, "/api/env/weather", "POST", {"preset": "HardRainNight"})
    _http_json(srv.port, "/api/env/vehicles", "POST", {"count": 2, "seed": 5})
    _http_json(srv.port, "/api/env/walkers", "POST", {"count": 2, "seed": 5})
    for _ in range(3):
        srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)

    assert len(srv._vehicles) == 2
    assert len(srv._walkers) == 2
    assert len(srv._controllers) == 2
    ctrls = list(srv._controllers)

    # Reset clears everything and resets weather to ClearNoon with lights OFF
    _http_json(srv.port, "/api/env/reset", "POST", {})
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert len(srv._vehicles) == 0
    assert len(srv._walkers) == 0
    assert len(srv._controllers) == 0
    assert all(c.stopped for c in ctrls)
    assert world._lm.is_on is False
    assert srv.get_status()["weather"]["preset"] == "ClearNoon"
    # Ego actor must NOT be destroyed by reset!
    assert ego.is_alive is True


def test_safe_json_dsl_events_and_validation(env_setup):
    srv, client, world, carla, ego, route = env_setup

    # Reject unknown / unsafe action
    with pytest.raises(HTTPError) as exc:
        _http_json(srv.port, "/api/env/event", "POST", {"action": {"type": "exec_python", "params": {}}})
    assert exc.value.code == 400

    # Valid ped_cross with too-small offset_m clamps to >= 18m ahead
    code, res = _http_json(
        srv.port,
        "/api/env/event",
        "POST",
        {
            "title": "Jaywalk",
            "location": {"mode": "ego_ahead", "offset_m": 3.0, "d_m": -3.5},
            "trigger": {"type": "immediate"},
            "action": {"type": "ped_cross", "params": {"direction": "right_to_left", "speed_mps": 2.0}},
        },
    )
    assert code == 202
    assert res["spec"]["location"]["offset_m"] >= 18.0
    srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
    assert len(srv._event_actors) == 1
    assert srv._event_actors[0].get_location().x >= 28.0  # s_c=10 + 18m

    # TL override freezes nearest TL then unfreezes after duration expires
    _http_json(
        srv.port,
        "/api/env/event",
        "POST",
        {"action": {"type": "tl_override", "params": {"tl_state": "red", "tl_duration_s": 1.0}}},
    )
    srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
    tl = world._tls[0]
    assert tl.frozen is True
    assert tl.tl_state == FC.TrafficLightState.Red
    # Advance > 1.0s
    for _ in range(22):
        srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
    assert tl.frozen is False


def test_telemetry_hud_status_serialization(env_setup):
    srv, client, world, carla, ego, route = env_setup
    srv.apply_pending(world, carla, ego, route, s_c=120.5, dt=0.05, client=client)
    srv.update_telemetry_from_run(
        t=12.4,
        frame=248,
        s_c=120.5,
        d_ax=-0.12,
        v=6.5,
        steer=0.08,
        accel=-1.0,
        th=0.0,
        br=0.25,
        cdt=0.045,
        dt=0.05,
        stop_state="APPROACH",
        dbg={
            "v_tgt": 8.0,
            "brake_src": "tl",
            "accel_src": "tl",
            "tl": {"col": "red", "d": 19.2, "lost": 0},
            "yolo_viz": [{"kind": "tl", "score": 0.91, "Z": 19.2, "color": "red"}],
            "stop_front_det": {"dist_m": 15.4, "conf": 0.88},
            "stop_right_det": {"dist_m": 14.9, "conf": 0.93},
        },
        dbg_r25={"wp_cmd": "R", "wp_b2s": 0.184, "wp_ms": 11.2},
    )
    srv.update_telemetry_from_run(
        t=12.45, frame=249, s_c=120.8, d_ax=-0.11, v=6.45, steer=0.07, accel=-1.2, th=0.0, br=0.28, cdt=0.046, dt=0.05,
        stop_state="APPROACH", dbg={"tl": {"col": "red", "d": 18.9, "lost": 0}, "brake_src": "tl"}, dbg_r25={"wp_b_eff": 0.21, "wp_cmd": "R"},
    )
    code, st = _http_json(srv.port, "/api/live/status")
    assert code == 200
    tel = st["telemetry"]
    assert tel["tl"]["color"] == "red"
    assert tel["tl"]["active"] is True
    assert tel["tl"]["distance_m"] == 18.9
    assert tel["wp_b"] == 0.21
    assert tel["jerk_mps3"] == -4.0
    assert tel["stop_state"] == "APPROACH"
    assert tel["wp_cmd"] == "R"
    assert tel["ctl_fps"] > 15.0


def test_mid_state_machine_walker_cancel_no_orphans(env_setup):
    srv, client, world, carla, ego, route = env_setup
    _http_json(srv.port, "/api/env/walkers", "POST", {"count": 4, "seed": 3})
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert len(srv._walkers) == 4
    assert len(srv._pending_attach) == 4

    # Cancel 3 walkers BEFORE tick N+1 controller attach
    _http_json(srv.port, "/api/env/walkers", "POST", {"count": 1, "seed": 3})
    # Tick 2 cancels the 3 walkers first and attaches only 1 controller (zero wasted controller spawns!)
    out2 = srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert out2["dynamic_walkers"] == 1
    assert out2["walkers_pending_attach"] == 0
    assert out2["walkers_pending_start"] == 1
    assert len(srv._controllers) == 1
    assert srv._controllers[0].started is False

    # Tick 3 starts the single surviving controller cleanly
    out3 = srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
    assert out3["walkers_pending_start"] == 0
    assert len(srv._walkers) == 1
    assert len(srv._controllers) == 1
    assert srv._controllers[0].started is True


def test_end_to_end_bridge_proxy_to_live_control(env_setup):
    import threading
    bus_app_dir = REPO_ROOT.parent / "road_bus_app"
    if str(bus_app_dir) not in sys.path:
        sys.path.insert(0, str(bus_app_dir))
    import bridge as B

    srv, client, world, carla, ego, route = env_setup
    cfg = json.loads((bus_app_dir / "config.json").read_text(encoding="utf-8-sig"))
    store = B.Store(cfg)
    store.unavailable("offline")
    proxy_srv = B.LocalServer(("127.0.0.1", 0), B.handler_for(store, 0))
    bport = proxy_srv.server_port
    proxy_srv.RequestHandlerClass = B.handler_for(store, bport, control_url=f"http://127.0.0.1:{srv.port}")
    bth = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    bth.start()
    try:
        # Weather + low_reflection_rain + night lighting through bridge.py proxy
        code, res = _http_json(
            bport,
            "/api/control/weather",
            "POST",
            {"preset": "HardRainNight", "low_reflection_rain": True},
        )
        assert code == 202 and res["ok"] is True
        code, res = _http_json(bport, "/api/control/walkers", "POST", {"count": 2, "seed": 17, "clear_m": 40})
        assert code == 202 and res["ok"] is True

        for _ in range(3):
            srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)

        code, st = _http_json(bport, "/api/control/status")
        assert code == 200 and st["ok"] is True and st["enabled"] is True
        assert st["weather"]["preset"] == "HardRainNight"
        assert st["weather"]["is_night"] is True
        assert st["weather"]["lights_on"] is True
        assert st["weather"]["precipitation_deposits"] <= LOW_REFLECTION_MAX_PUDDLES
        assert st["weather"]["wetness"] <= LOW_REFLECTION_MAX_WETNESS
        assert st["npcs"]["walkers"] == 2
        assert st["npcs"]["walkers_pending_attach"] == 0
        assert st["npcs"]["walkers_pending_start"] == 0
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        bth.join()


def test_async_apply_batch_does_not_double_destroy(env_setup):
    srv, _client, world, carla, ego, route = env_setup
    destroy_calls = []

    class _AsyncBatchClient:
        def __init__(self):
            self.batches = []

        def get_trafficmanager(self, port=8000):
            return FC.TrafficManager(port)

        def apply_batch(self, cmds):
            # Mimic real CARLA sync mode: batch queued for next tick, actor.is_alive stays True now
            self.batches.append(list(cmds))

    async_client = _AsyncBatchClient()
    _http_json(srv.port, "/api/env/vehicles", "POST", {"count": 2, "seed": 7})
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=async_client)
    assert len(srv._vehicles) == 2
    for v in srv._vehicles:
        orig_destroy = v.destroy
        v.destroy = lambda _orig=orig_destroy: (destroy_calls.append(1), _orig())

    _http_json(srv.port, "/api/env/vehicles", "POST", {"count": 0})
    srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=async_client)
    assert len(async_client.batches) == 1
    assert len(async_client.batches[0]) == 2
    assert destroy_calls == [], "must not double-call actor.destroy() after successful apply_batch"


def test_sync_mode_unregistered_spawn_grace_and_zero_strays():
    """Regression test for real CARLA 0.9.15 sync mode: try_spawn_actor returns is_alive=False until next world.tick()."""
    carla = _fake_carla_ns()

    class _SyncActor(_FakeActor):
        def __init__(self, world, type_id, tf, parent=None):
            super().__init__(world, type_id, tf, parent=parent)
            self._registered = False
            self._destroyed = False

        @property
        def is_alive(self):
            return self._registered and not self._destroyed and (self in self.world.actors)

        def destroy(self):
            self._destroyed = True
            return super().destroy()

    class _SyncWorld(_FakeWorld):
        def spawn_actor(self, bp, tf, attach_to=None):
            a = _SyncActor(self, bp.id, tf, parent=attach_to)
            a.bp_attrs = dict(bp.attrs)
            self.actors.append(a)
            return a

        try_spawn_actor = spawn_actor

        def tick(self, seconds=0.0):
            # Mimic CARLA 0.9.15: newly spawned actors flip is_alive=True on the NEXT world.tick()
            for a in self.actors:
                if isinstance(a, _SyncActor) and not a._destroyed:
                    a._registered = True
            return super().tick(seconds)

    world = _SyncWorld()
    client = _FakeClient(world)
    ego = world.spawn_actor(_FakeBP("vehicle.mitsubishi.fusorosa"), FC.Transform(FC.Location(0.0, 0.0, 0.0)))
    world.tick()  # ego registered
    assert ego.is_alive is True
    route = _FakeRoute()

    srv = LiveControlServer(port=0, log=lambda *_: None)
    try:
        # Enable night lighting + spawn 3 vehicles + 3 walkers + 1 ped_cross event on the SAME tick
        _http_json(srv.port, "/api/env/weather", "POST", {"preset": "ClearNight"})
        _http_json(srv.port, "/api/env/vehicles", "POST", {"count": 3, "seed": 42})
        _http_json(srv.port, "/api/env/walkers", "POST", {"count": 3, "seed": 42})
        _http_json(
            srv.port,
            "/api/env/event",
            "POST",
            {"location": {"mode": "ego_ahead", "offset_m": 25.0, "d_m": -3.0}, "trigger": {"type": "immediate"}, "action": {"type": "ped_cross", "params": {"speed_mps": 1.5}}},
        )

        # Tick N (before next world.tick()): all newly spawned actors report is_alive == False!
        out1 = srv.apply_pending(world, carla, ego, route, s_c=0.0, dt=0.05, client=client)
        assert all(v.is_alive is False for v in srv._vehicles)
        assert all(w.is_alive is False for w in srv._walkers)
        assert out1["dynamic_vehicles"] == 3
        assert out1["dynamic_walkers"] == 3
        assert out1["event_actors"] == 1
        assert len(srv.dynamic_actors()) == 7  # calls _prune_dead() on same tick — must NOT drop any!
        srv.has_hazard(ego)                    # calls dynamic_actors() -> _prune_dead() — must NOT drop any!
        _, st1 = _http_json(srv.port, "/api/live/status")
        assert st1["npcs"]["vehicles"] == 3
        assert st1["npcs"]["walkers"] == 3
        assert st1["npcs"]["walkers_pending_attach"] == 3
        # Night headlights applied on tick N despite is_alive == False
        assert all(int(v.light_state) == (_FakeVehicleLightState.LowBeam | _FakeVehicleLightState.Position) for v in srv._vehicles)

        # World ticks -> tick N actors become is_alive == True; tick N+1 attaches walker controllers (which start is_alive=False!)
        world.tick()
        assert all(v.is_alive is True for v in srv._vehicles)
        assert all(w.is_alive is True for w in srv._walkers)
        out2 = srv.apply_pending(world, carla, ego, route, s_c=1.0, dt=0.05, client=client)
        assert out2["dynamic_vehicles"] == 3
        assert out2["dynamic_walkers"] == 3
        assert out2["walkers_pending_attach"] == 0
        assert out2["walkers_pending_start"] == 3
        assert len(srv._controllers) == 3
        assert all(c.is_alive is False for c in srv._controllers)  # not ticked yet, MUST stay tracked!

        # World ticks -> controllers become is_alive == True; tick N+2 starts all 3 walker controllers!
        world.tick()
        assert all(c.is_alive is True for c in srv._controllers)
        out3 = srv.apply_pending(world, carla, ego, route, s_c=2.0, dt=0.05, client=client)
        assert out3["walkers_pending_start"] == 0
        assert all(c.started for c in srv._controllers)

        # After grace period expires (>2 ticks), an externally destroyed actor IS properly pruned
        victim = srv._vehicles[-1]
        victim.destroy()
        world.tick()
        srv.apply_pending(world, carla, ego, route, s_c=3.0, dt=0.05, client=client)
        assert len(srv._vehicles) == 2

        # Reset destroys ALL remaining dynamic actors (vehicles, walkers, controllers, event actors) -> zero strays!
        _http_json(srv.port, "/api/env/reset", "POST", {})
        srv.apply_pending(world, carla, ego, route, s_c=4.0, dt=0.05, client=client)
        assert [a for a in world.actors if a is not ego] == []
        assert ego.is_alive is True
    finally:
        srv.cleanup(client=client, world=world, carla=carla, close_server=True)


def test_static_security_no_eval_exec_or_world_tick():
    for fname in ("live_control.py", "live_events.py"):
        src = (REPO_ROOT / "carla_bridge" / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in ("eval", "exec", "compile"), f"{fname} must not call {node.func.id}"
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "tick", f"{fname} must NEVER call world.tick()"


def test_new_json_dsl_actions_multi_actor_and_zero_strays(env_setup):
    srv, client, world, carla, ego, route = env_setup
    # Add volkswagen van blueprint to fake library for veh_parked_obstacle
    world._lib._bps["vehicle.volkswagen.t2"] = _FakeBP("vehicle.volkswagen.t2", wheels=4)

    # 1. ped_group_cross spawns 3 walkers & cleans up all 3 cleanly
    code, res = _http_json(
        srv.port,
        "/api/env/event",
        "POST",
        {
            "id": "grp_1",
            "title": "Crosswalk Group",
            "location": {"mode": "ego_ahead", "offset_m": 25.0},
            "trigger": {"type": "immediate"},
            "action": {"type": "ped_group_cross", "params": {"count": 3, "direction": "left_to_right", "speed_mps": 2.5}},
        },
    )
    assert code == 202
    assert res["spec"]["location"]["d_m"] == 3.5  # direction-aware default!
    srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
    assert len(srv._event_actors) == 3
    # Cancel group event -> destroys ALL 3 walkers (stray == 0)
    code, _ = _http_json(srv.port, "/api/env/event/cancel", "POST", {"id": "grp_1"})
    assert code == 202
    srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
    assert len(srv._event_actors) == 0
    assert [a for a in world.actors if a is not ego] == []

    # 2. veh_parked_obstacle with ped_emerge=True spawns 2 actors (van + ped)
    code, _ = _http_json(
        srv.port,
        "/api/env/event",
        "POST",
        {
            "id": "occ_1",
            "title": "Occluded Ped",
            "location": {"mode": "ego_ahead", "offset_m": 22.0, "d_m": -2.4},
            "trigger": {"type": "immediate"},
            "action": {"type": "veh_parked_obstacle", "params": {"ped_emerge": True, "duration_s": 5.0}},
        },
    )
    assert code == 202
    srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
    assert len(srv._event_actors) == 2

    # 3. veh_cutin & veh_cross_traffic spawn & move smoothly
    _http_json(
        srv.port,
        "/api/env/event",
        "POST",
        {
            "id": "cut_1",
            "title": "Left Cutin",
            "location": {"mode": "ego_ahead", "offset_m": 24.0},
            "trigger": {"type": "immediate"},
            "action": {"type": "veh_cutin", "params": {"from_d_m": 3.4, "to_d_m": 0.0, "speed_mps": 5.0}},
        },
    )
    _http_json(
        srv.port,
        "/api/env/event",
        "POST",
        {
            "id": "cross_1",
            "title": "RTOR Left Cross",
            "location": {"mode": "ego_ahead", "offset_m": 24.0},
            "trigger": {"type": "immediate"},
            "action": {"type": "veh_cross_traffic", "params": {"direction": "left_to_right", "speed_mps": 8.0}},
        },
    )
    srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
    assert len(srv._event_actors) == 4
    # Step a few ticks to verify motion without errors
    for _ in range(10):
        srv.apply_pending(world, carla, ego, route, s_c=12.0, dt=0.2, client=client)
    assert srv.get_status()["last_error"] is None

    # Cancel all active events -> zero strays!
    _http_json(srv.port, "/api/env/event/cancel", "POST", {})
    srv.apply_pending(world, carla, ego, route, s_c=14.0, dt=0.05, client=client)
    assert len(srv._event_actors) == 0
    assert [a for a in world.actors if a is not ego] == []


def test_custom_scenario_registration_catalog_dry_run_plan_and_trigger(env_setup):
    srv, client, world, carla, ego, route = env_setup
    srv.apply_pending(world, carla, ego, route, s_c=50.0, dt=0.05, client=client)

    # 1. GET /api/env/scenarios returns built-in catalog + schema specs
    code, cat = _http_json(srv.port, "/api/env/scenarios")
    assert code == 200 and cat["ok"] is True
    assert len(cat["builtin"]) >= 10
    assert "veh_cross_traffic" in cat["supported_actions"]
    assert "ped_group_cross" in cat["action_specs"]

    # 2. Dry-run execution plan resolves target s/d/pose & safety clamps without touching CARLA
    code, plan_res = _http_json(
        srv.port,
        "/api/env/event/plan",
        "POST",
        {
            "title": "Planned Ped",
            "location": {"mode": "route_s", "s_m": 55.0, "d_m": -3.5},
            "trigger": {"type": "distance", "distance_m": 25.0},
            "action": {"type": "ped_cross", "params": {"speed_mps": 1.6}},
        },
    )
    assert code == 200 and plan_res["ok"] is True
    plan = plan_res["plan"]
    assert plan["ahead_clamped"] is True  # 55.0 < 50.0 + 18.0 -> clamped to 68.0
    assert plan["s_target"] == 68.0
    assert plan["actor_count"] == 1
    assert plan["pose"] is not None
    assert len(srv._event_actors) == 0  # dry-run never spawns!

    # 3. Register a multi-step custom scenario bundle (weather + delayed cross-traffic)
    code, reg = _http_json(
        srv.port,
        "/api/env/scenarios",
        "POST",
        {
            "id": "prof_demo_rtor_rain",
            "title": "Professor Demo: Night Rain + RTOR Cross Traffic",
            "category": "demo",
            "events": [
                {
                    "title": "Switch MidRainyNight",
                    "location": {"mode": "ego_ahead", "offset_m": 20.0},
                    "trigger": {"type": "immediate"},
                    "action": {"type": "weather_change", "params": {"weather_preset": "MidRainyNight"}},
                },
                {
                    "title": "Left Cross Traffic",
                    "location": {"mode": "ego_ahead", "offset_m": 24.0},
                    "trigger": {"type": "delay", "delay_s": 0.2},
                    "action": {"type": "veh_cross_traffic", "params": {"direction": "left_to_right", "speed_mps": 6.0}},
                },
            ],
        },
    )
    assert code == 201 and reg["ok"] is True
    assert reg["scenario"]["id"] == "prof_demo_rtor_rain"
    assert len(reg["scenario"]["events"]) == 2

    # Reject reserved builtin_ prefix or unknown action
    with pytest.raises(HTTPError) as exc:
        _http_json(srv.port, "/api/env/scenarios", "POST", {"id": "builtin_hack", "action": {"type": "ped_cross"}})
    assert exc.value.code == 400

    # 4. Trigger registered custom scenario via HTTP API
    code, trig = _http_json(srv.port, "/api/env/scenarios/trigger", "POST", {"id": "prof_demo_rtor_rain"})
    assert code == 202 and trig["ok"] is True
    assert len(trig["events"]) == 2

    # Tick 1 applies weather immediately & arms delayed cross-traffic; after 0.25s cross-traffic spawns
    srv.apply_pending(world, carla, ego, route, s_c=50.0, dt=0.1, client=client)
    assert srv.get_status()["weather"]["preset"] == "MidRainyNight"
    assert world._lm.is_on is True
    srv.apply_pending(world, carla, ego, route, s_c=50.5, dt=0.15, client=client)
    assert len(srv._event_actors) == 1

    # Reset clears everything cleanly (stray=0)
    _http_json(srv.port, "/api/env/reset", "POST", {})
    srv.apply_pending(world, carla, ego, route, s_c=51.0, dt=0.05, client=client)
    assert [a for a in world.actors if a is not ego] == []


def test_fsd_v15_rtor_ped_tl_and_3cam_telemetry_and_bridge_e2e(env_setup):
    import threading
    bus_app_dir = REPO_ROOT.parent / "road_bus_app"
    if str(bus_app_dir) not in sys.path:
        sys.path.insert(0, str(bus_app_dir))
    import bridge as B

    srv, client, world, carla, ego, route = env_setup
    srv.apply_pending(world, carla, ego, route, s_c=650.0, dt=0.05, client=client)

    # Verify all 2026 strict Korean RTOR states + PED TL separation + 3-camera side vision + law compliance badges
    for rtor_state, ped_col, pause_s, exp_target, exp_rule, sv in (
        ("PAUSE_PED_RED", "red", 0.90, 1.55, "RTOR_FULL_STOP", {"pax_n": 0, "left_n": 0, "veto": False}),
        ("GO_AFTER_PAUSE", "red", 1.55, 1.55, "RTOR_PROCEED", {"pax_n": 0, "left_n": 0, "veto": False}),
        ("PAUSE_3S", "green", 1.80, 3.05, "RTOR_FULL_STOP", {"pax_n": 0, "left_n": 0, "veto": False}),
        ("HOLD_PED", "green", 0.0, 3.05, "RTOR_HOLD", {"pax_n": 0, "left_n": 0, "veto": False}),
        ("HOLD_CROSS_VEH", "green", 2.70, 3.05, "RTOR_HOLD", {"pax_n": 0, "left_n": 1, "veto": True, "veto_reason": "left_veh", "cross_veh": True}),
        ("GO_AFTER_3S", "green", 3.05, 3.05, "RTOR_PROCEED", {"pax_n": 0, "left_n": 0, "veto": False}),
    ):
        srv.update_telemetry_from_run(
            t=42.0, frame=840, s_c=650.0, d_ax=0.15, v=0.2, steer=0.12, accel=-0.8, th=0.0, br=0.2, cdt=0.048, dt=0.05,
            stop_state="DRIVE",
            dbg={
                "v_tgt": 0.0, "brake_src": "tl", "accel_src": "tl",
                "tl": {"col": "red", "d": 6.5, "lost": 0, "ped_col": ped_col, "rtor_state": rtor_state, "rtor_pause_s": pause_s},
                "rtor_cross_boxes": [{"dist_est_m": 11.4}] if rtor_state == "HOLD_CROSS_VEH" else [],
                "side_vision": sv,
                "stop_front_det": {"dist_m": 28.0, "conf": 0.86},
                "stop_right_det": {"dist_m": 27.4, "conf": 0.94},
                "vis_risk": 0.35, "aux_seg_on": 1,
            },
            dbg_r25={
                "wp_cmd": "R", "wp_b_eff": 0.14, "wp_ms": 8.4,
                "tl_ped_col": ped_col, "tl_rtor_state": rtor_state, "tl_rtor_pause_s": pause_s, "tl_stop_dock_prio": 0,
                "tl_rtor_cross_n": 1 if rtor_state == "HOLD_CROSS_VEH" else 0,
                "tl_rtor_cross_dist": 11.4 if rtor_state == "HOLD_CROSS_VEH" else None,
            },
        )
        tel = srv.get_status()["telemetry"]
        assert tel["ped_tl"]["color"] == ped_col and tel["ped_tl"]["active"] is True
        assert tel["rtor"]["state"] == rtor_state
        assert tel["rtor"]["pause_s"] == pause_s
        assert tel["rtor"]["pause_target_s"] == exp_target
        assert tel["rtor"]["strict_2026"] is True
        assert tel["rtor"]["full_stop_required"] is True
        assert tel["rtor"]["law_ref"] == "KR_RTA_2026_SCHEDULE2"
        assert tel["cameras"] == {"layout": "3cam_wide", "count": 3, "feeds": ["front", "left", "right_wide"]}
        assert tel["law_compliance"]["veh_tl_rule"] == exp_rule
        assert tel["law_compliance"]["rtor_rule"] == rtor_state
        assert tel["law_compliance"]["rtor_2026_strict"] is True
        assert tel["law_compliance"]["rtor_full_stop_ok"] is True
        assert tel["law_compliance"]["lane_ok"] is True
        if rtor_state == "HOLD_CROSS_VEH":
            assert tel["side_vision"]["cross_veh"] is True
            assert tel["rtor"]["cross_n"] == 1
            assert tel["rtor"]["cross_dist_m"] == 11.4
            assert tel["law_compliance"]["side_safety"] == "CROSS_TRAFFIC"

    # Full E2E dashboard proxy check: bridge.py -> live_control.py for scenario registration, plan, trigger, cancel
    cfg = json.loads((bus_app_dir / "config.json").read_text(encoding="utf-8-sig"))
    store = B.Store(cfg)
    store.unavailable("offline")
    proxy_srv = B.LocalServer(("127.0.0.1", 0), B.handler_for(store, 0))
    bport = proxy_srv.server_port
    proxy_srv.RequestHandlerClass = B.handler_for(store, bport, control_url=f"http://127.0.0.1:{srv.port}")
    bth = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    bth.start()
    try:
        code, cat = _http_json(bport, "/api/control/scenarios")
        assert code == 200 and cat["ok"] is True and len(cat["builtin"]) >= 10

        code, plan = _http_json(
            bport,
            "/api/control/event/plan",
            "POST",
            {"title": "Proxy Plan", "location": {"mode": "ego_ahead", "offset_m": 25}, "action": {"type": "veh_cutin", "params": {}}},
        )
        assert code == 200 and plan["ok"] is True and plan["plan"]["actor_count"] == 1

        code, reg = _http_json(
            bport,
            "/api/control/scenarios",
            "POST",
            {"id": "proxy_custom_1", "title": "Proxy Custom Ped", "action": {"type": "ped_cross", "params": {"speed_mps": 1.7}}, "trigger_now": True},
        )
        assert code == 202 and reg["ok"] is True and reg["queued"] is True

        srv.apply_pending(world, carla, ego, route, s_c=650.0, dt=0.05, client=client)
        assert len(srv._event_actors) == 1

        code, st = _http_json(bport, "/api/control/status")
        assert code == 200 and st["telemetry"]["rtor"]["state"] == "GO_AFTER_3S"
        assert st["events"]["custom_scenarios"] == 1

        code, can = _http_json(bport, "/api/control/event/cancel", "POST", {})
        assert code == 202 and can["ok"] is True
        srv.apply_pending(world, carla, ego, route, s_c=651.0, dt=0.05, client=client)
        assert [a for a in world.actors if a is not ego] == []
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        bth.join()


def test_stop3_no_traffic_zone_guard_and_zero_strays():
    """Stop 3 no-traffic guard skips Stop 3 spawn points and clears nearby NPC vehicles when ego passes Stop 3 (stray=0)."""
    carla = _fake_carla_ns()
    spawn_xy = [
        # Inside Stop 3 corridor (MUST be skipped during dynamic NPC vehicle spawning)
        (-7.38, 69.74),    # exact stop3
        (-20.0, 69.72),    # stop3 approach straight
        (10.0, 69.76),     # stop3 departure straight
        (-35.0, 71.0),     # stop3 entry curve
        # Safe spawn points far away from both ego (58.3, 129.4) and Stop 3 corridor
        (105.0, -55.0),
        (-110.0, 15.0),
        (110.0, 20.0),
    ]
    world = _FakeWorld(spawn_xy=spawn_xy)
    client = _FakeClient(world)
    # Start ego at Town10HD stop1 (58.3, 129.4), well outside Stop 3 guard radius
    ego = world.spawn_actor(_FakeBP("vehicle.mitsubishi.fusorosa"), FC.Transform(FC.Location(58.3, 129.4, 0.0)))
    route = _FakeRoute()

    srv = LiveControlServer(port=0, log=lambda *_: None)
    try:
        # 1) Request 6 NPC vehicles: only the 3 safe points outside Stop 3 corridor should spawn
        code, _ = _http_json(srv.port, "/api/env/vehicles", "POST", {"count": 6, "seed": 7, "clear_m": 35.0})
        assert code == 202
        out1 = srv.apply_pending(world, carla, ego, route, s_c=10.0, dt=0.05, client=client)
        assert world.tick_calls == 0
        assert out1["dynamic_vehicles"] == 3
        for v in srv._vehicles:
            loc = v.get_location()
            for px, py in STOP3_CORRIDOR_XY:
                assert math.hypot(loc.x - px, loc.y - py) >= STOP3_SPAWN_CLEAR_M

        # 2) Simulate two NPCs wandering via TrafficManager into Stop 3 while 1 NPC stays far away
        npc_pass_left, npc_ahead_s3, npc_far = srv._vehicles
        npc_pass_left.set_transform(FC.Transform(FC.Location(STOP3_CENTER_XY[0], STOP3_CENTER_XY[1] - 3.6, 0.0)))
        npc_ahead_s3.set_transform(FC.Transform(FC.Location(12.0, 69.8, 0.0)))
        npc_far.set_transform(FC.Transform(FC.Location(105.0, -55.0, 0.0)))

        # While ego is still far from Stop 3, per-tick guard does NOT disturb vehicles
        out2 = srv.apply_pending(world, carla, ego, route, s_c=20.0, dt=0.05, client=client)
        assert out2["stop3_cleared"] == 0
        assert len(srv._vehicles) == 3

        # 3) Move ego into Stop 3 corridor (approaching/stopping at stop3) -> nearby NPCs cleared immediately, ego & far NPC safe!
        ego.set_transform(FC.Transform(FC.Location(STOP3_CENTER_XY[0] - 12.0, STOP3_CENTER_XY[1], 0.0)))
        out3 = srv.apply_pending(world, carla, ego, route, s_c=226.0, dt=0.05, client=client)
        assert world.tick_calls == 0
        assert out3["stop3_cleared"] == 2
        assert out3["dynamic_vehicles"] == 1
        assert srv._vehicles == [npc_far]
        assert npc_pass_left.is_alive is False
        assert npc_ahead_s3.is_alive is False
        assert npc_far.is_alive is True
        assert ego.is_alive is True

        _, st = _http_json(srv.port, "/api/live/status")
        assert st["npcs"]["stop3_no_traffic"] is True
        assert st["npcs"]["stop3_cleared"] == 2
        assert st["npcs"]["vehicles"] == 1

        # 4) Cleanup leaves zero stray actors and never touches ego
        srv.cleanup(client=client, world=world, carla=carla, close_server=False)
        assert [a for a in world.actors if a is not ego] == []
        assert ego.is_alive is True
        assert world.tick_calls == 0
    finally:
        srv.cleanup(client=client, world=world, carla=carla, close_server=True)


