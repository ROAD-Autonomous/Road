"""Thread-safe real-time CARLA environment control & FSD telemetry backend (carla_bridge only).

Architecture (Single CARLA Owner):
- Runs a lightweight localhost-only HTTP server (default 127.0.0.1:8767) in a daemon thread.
- HTTP endpoints validate inputs and enqueue commands into a thread-safe `queue.Queue`.
- `eval/carla_run.py` owns the synchronous `world.tick()` loop and calls:
      live.apply_pending(world, carla, ego, route, s_c, dt, client=client, telemetry=...)
  once per tick. This module NEVER calls `world.tick()`, NEVER imports `eval`/`exec`,
  and NEVER leaks into `road_vision/road_vision/` (R1 pure-vision safe).
- Dynamic walkers use a strict 2-tick AI startup state machine (spawn on tick N,
  attach `controller.ai.walker` on tick N+1, `start()` + `go_to_location()` on tick N+2).
- Every dynamic actor (vehicles, walkers, controllers, safe JSON-DSL event actors) is
  tracked and destroyed in `cleanup()` (and on `POST /api/env/reset`).
"""

from __future__ import annotations

import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import queue
import random
import socket
import threading
import time
from urllib.parse import urlsplit

try:
    from .live_events import (
        ALLOWED_EVENT_ACTIONS,
        ALLOWED_LOCATION_MODES,
        ALLOWED_TRIGGER_TYPES,
        ALLOWED_VEHICLE_BLUEPRINTS,
        BUILTIN_SCENARIO_CATALOG,
        EVENT_ACTION_SPECS,
        LiveEventEngine,
        MAX_EVENT_ROUTE_SNAP_M,
        MIN_EVENT_AHEAD_M,
        plan_event_execution,
        validate_event_payload as _validate_event_payload_core,
        validate_scenario_definition as _validate_scenario_definition_core,
    )
except ImportError:
    from live_events import (
        ALLOWED_EVENT_ACTIONS,
        ALLOWED_LOCATION_MODES,
        ALLOWED_TRIGGER_TYPES,
        ALLOWED_VEHICLE_BLUEPRINTS,
        BUILTIN_SCENARIO_CATALOG,
        EVENT_ACTION_SPECS,
        LiveEventEngine,
        MAX_EVENT_ROUTE_SNAP_M,
        MIN_EVENT_AHEAD_M,
        plan_event_execution,
        validate_event_payload as _validate_event_payload_core,
        validate_scenario_definition as _validate_scenario_definition_core,
    )


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8767
DEFAULT_TM_PORT = 8000
MIN_CLEAR_M = 35.0
MAX_CLEAR_M = 150.0
MAX_VEHICLES = 30
MAX_WALKERS = 50
MAX_BODY_BYTES = 65536
NIGHT_SUN_ALT_THRESHOLD = 5.0
LOW_REFLECTION_MAX_PUDDLES = 20.0
LOW_REFLECTION_MAX_WETNESS = 30.0
SYNC_SPAWN_GRACE_TICKS = 2

# Town10HD route9 Stop 3 no-traffic corridor (stop3 s=237.9m at (-7.38, 69.74), s in [195..272m])
STOP3_CENTER_XY: tuple[float, float] = (-7.38, 69.74)
STOP3_CORRIDOR_XY: tuple[tuple[float, float], ...] = (
    (-41.54, 80.27),  # s ~= 198m
    (-35.21, 70.90),  # s ~= 210m
    (-21.37, 69.72),  # s ~= 224m
    (-7.38, 69.74),   # s ~= 237.9m (stop3 exact)
    (8.62, 69.76),    # s ~= 254m
    (24.62, 69.78),   # s ~= 270m
)
STOP3_SPAWN_CLEAR_M = 35.0
STOP3_EGO_GUARD_M = 45.0
STOP3_VEHICLE_CLEAR_M = 32.0
STOP3_CORRIDOR_CLEAR_M = 15.0

# Exact CARLA 0.9.15 parameter defaults for the 9 primary presets (used directly in
# tests/fake_carla and as defaults when building custom WeatherParameters).
WEATHER_PRESETS: dict[str, dict[str, float]] = {
    "ClearNoon": {
        "sun_altitude_angle": 45.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 5.0,
        "precipitation": 0.0,
        "precipitation_deposits": 0.0,
        "wetness": 0.0,
        "fog_density": 2.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 10.0,
    },
    "CloudyNoon": {
        "sun_altitude_angle": 45.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 60.0,
        "precipitation": 0.0,
        "precipitation_deposits": 0.0,
        "wetness": 0.0,
        "fog_density": 3.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 10.0,
    },
    "WetNoon": {
        "sun_altitude_angle": 45.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 5.0,
        "precipitation": 0.0,
        "precipitation_deposits": 50.0,
        "wetness": 40.0,
        "fog_density": 3.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 10.0,
    },
    "SoftRainNoon": {
        "sun_altitude_angle": 45.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 20.0,
        "precipitation": 30.0,
        "precipitation_deposits": 50.0,
        "wetness": 30.0,
        "fog_density": 3.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 30.0,
    },
    "MidRainyNoon": {
        "sun_altitude_angle": 45.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 60.0,
        "precipitation": 60.0,
        "precipitation_deposits": 60.0,
        "wetness": 60.0,
        "fog_density": 3.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 60.0,
    },
    "HardRainNoon": {
        "sun_altitude_angle": 45.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 100.0,
        "precipitation": 100.0,
        "precipitation_deposits": 90.0,
        "wetness": 80.0,
        "fog_density": 7.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 100.0,
    },
    "ClearSunset": {
        "sun_altitude_angle": 15.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 5.0,
        "precipitation": 0.0,
        "precipitation_deposits": 0.0,
        "wetness": 0.0,
        "fog_density": 2.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 10.0,
    },
    "ClearNight": {
        "sun_altitude_angle": -90.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 5.0,
        "precipitation": 0.0,
        "precipitation_deposits": 0.0,
        "wetness": 0.0,
        "fog_density": 60.0,
        "fog_distance": 75.0,
        "fog_falloff": 1.0,
        "wind_intensity": 10.0,
    },
    "MidRainyNight": {
        "sun_altitude_angle": -90.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 80.0,
        "precipitation": 60.0,
        "precipitation_deposits": 60.0,
        "wetness": 80.0,
        "fog_density": 60.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 60.0,
    },
    "HardRainNight": {
        "sun_altitude_angle": -90.0,
        "sun_azimuth_angle": -1.0,
        "cloudiness": 100.0,
        "precipitation": 100.0,
        "precipitation_deposits": 90.0,
        "wetness": 100.0,
        "fog_density": 100.0,
        "fog_distance": 0.75,
        "fog_falloff": 0.1,
        "wind_intensity": 100.0,
    },
}

WEATHER_FIELD_LIMITS: dict[str, tuple[float, float]] = {
    "sun_altitude_angle": (-90.0, 90.0),
    "sun_azimuth_angle": (-1.0, 360.0),
    "cloudiness": (0.0, 100.0),
    "precipitation": (0.0, 100.0),
    "precipitation_deposits": (0.0, 100.0),
    "wetness": (0.0, 100.0),
    "fog_density": (0.0, 100.0),
    "fog_distance": (0.0, 1000.0),
    "fog_falloff": (0.0, 10.0),
    "wind_intensity": (0.0, 100.0),
}

WEATHER_ALIASES: dict[str, str] = {
    "rain": "precipitation",
    "puddles": "precipitation_deposits",
    "fog": "fog_density",
    "sun_altitude": "sun_altitude_angle",
    "sun_azimuth": "sun_azimuth_angle",
    "wind": "wind_intensity",
}


def _finite_float(val, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite")
    if out < lo or out > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return out


def _int_range(val, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer")
    if val < lo or val > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return int(val)


def _far(loc, points, min_dist: float) -> bool:
    return all(math.hypot(loc.x - px, loc.y - py) >= min_dist for px, py in points)


def _min_dist_to_points(x: float, y: float, points) -> float:
    return min((math.hypot(x - px, y - py) for px, py in points), default=float("inf"))


def _actor_alive(actor) -> bool:
    if actor is None:
        return False
    try:
        return bool(getattr(actor, "is_alive", True))
    except Exception:
        return False


def _bp_ids(bpl, pattern: str) -> list[str]:
    return sorted(b.id for b in bpl.filter(pattern))


def _set_vehicle_lights(vehicle, carla, enable: bool, alive_fn=_actor_alive) -> bool:
    if vehicle is None or not alive_fn(vehicle) or not hasattr(vehicle, "set_light_state"):
        return False
    vls = getattr(carla, "VehicleLightState", None)
    if vls is not None:
        if enable:
            bits = int(getattr(vls, "LowBeam", 2)) | int(getattr(vls, "Position", 1))
            try:
                state = vls(bits)
            except Exception:
                state = bits
        else:
            state = getattr(vls, "NONE", 0)
    else:
        state = 3 if enable else 0
    try:
        vehicle.set_light_state(state)
        return True
    except Exception:
        return False


def apply_night_lighting(world, carla, ego=None, vehicles=(), enable: bool = True, alive_fn=_actor_alive) -> dict:
    """Toggle CARLA streetlights (LightGroup.Street) and ego/NPC vehicle headlights.

    Safe across real CARLA 0.9.15 (Boost.Python LightManager + VehicleLightState) and mock worlds.
    """
    street_ok = False
    vehicles_updated = 0

    lm = None
    if world is not None and hasattr(world, "get_lightmanager"):
        try:
            lm = world.get_lightmanager()
        except Exception:
            lm = None
    if lm is not None:
        try:
            lg = getattr(carla, "LightGroup", None)
            street_group = getattr(lg, "Street", None) if lg is not None else None
            if hasattr(lm, "get_all_lights"):
                lights = lm.get_all_lights(street_group) if street_group is not None else lm.get_all_lights()
            else:
                lights = street_group
            if enable:
                lm.turn_on(lights)
            else:
                lm.turn_off(lights)
            street_ok = True
        except Exception:
            street_ok = False

    seen: set[int] = set()
    targets = []
    if ego is not None:
        targets.append(ego)
    targets.extend(vehicles or ())
    if world is not None and hasattr(world, "get_actors"):
        try:
            actors_obj = world.get_actors()
            if hasattr(actors_obj, "filter"):
                targets.extend(list(actors_obj.filter("vehicle.*")))
        except Exception:
            pass

    for v in targets:
        vid = getattr(v, "id", id(v))
        if vid in seen:
            continue
        seen.add(vid)
        if _set_vehicle_lights(v, carla, enable, alive_fn=alive_fn):
            vehicles_updated += 1

    return {
        "lights_on": bool(enable),
        "streetlights_applied": street_ok,
        "vehicles_updated": vehicles_updated,
    }


def validate_weather_payload(payload: dict, current: dict) -> dict:
    """Validate and normalize a POST /api/env/weather payload."""
    if not isinstance(payload, dict):
        raise ValueError("weather payload must be a JSON object")

    preset = payload.get("preset")
    if preset is not None:
        if not isinstance(preset, str) or not preset.strip():
            raise ValueError("preset must be a non-empty string")
        preset = preset.strip()
        if preset not in WEATHER_PRESETS:
            raise ValueError(f"unsupported weather preset: {preset!r}; allowed: {sorted(WEATHER_PRESETS)}")
        state = dict(WEATHER_PRESETS[preset])
        state["preset"] = preset
    else:
        state = {k: float(current.get(k, WEATHER_PRESETS["ClearNoon"][k])) for k in WEATHER_FIELD_LIMITS}
        state["preset"] = current.get("preset", "Custom")

    normalized: dict[str, object] = {}
    for raw_k, raw_v in payload.items():
        k = WEATHER_ALIASES.get(raw_k, raw_k)
        normalized[k] = raw_v

    custom_changed = False
    for field, (lo, hi) in WEATHER_FIELD_LIMITS.items():
        if field in normalized and normalized[field] is not None:
            state[field] = _finite_float(normalized[field], field, lo, hi)
            custom_changed = True

    if preset is None and custom_changed:
        state["preset"] = "Custom"

    low_refl = payload.get("low_reflection_rain", current.get("low_reflection_rain", False))
    if not isinstance(low_refl, bool):
        raise ValueError("low_reflection_rain must be a boolean")
    state["low_reflection_rain"] = low_refl

    auto_night = payload.get("auto_night_lights", current.get("auto_night_lights", True))
    if not isinstance(auto_night, bool):
        raise ValueError("auto_night_lights must be a boolean")
    state["auto_night_lights"] = auto_night

    lights_override = payload.get("lights", "auto")
    if lights_override not in ("auto", "on", "off"):
        raise ValueError("lights must be 'auto', 'on', or 'off'")
    state["lights_mode"] = lights_override

    if low_refl:
        state["precipitation_deposits"] = min(float(state["precipitation_deposits"]), LOW_REFLECTION_MAX_PUDDLES)
        state["wetness"] = min(float(state["wetness"]), LOW_REFLECTION_MAX_WETNESS)

    state["is_night"] = bool(float(state["sun_altitude_angle"]) < NIGHT_SUN_ALT_THRESHOLD)
    return state


def validate_vehicles_payload(payload: dict, current_seed: int, default_clear_m: float) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("vehicles payload must be a JSON object")
    if "count" not in payload:
        raise ValueError("count is required")
    count = _int_range(payload["count"], "count", 0, MAX_VEHICLES)
    seed = current_seed if payload.get("seed") is None else _int_range(payload["seed"], "seed", 0, 2**31 - 1)
    raw_clear = default_clear_m if payload.get("clear_m") is None else _finite_float(payload["clear_m"], "clear_m", 0.0, MAX_CLEAR_M)
    clear_m = max(MIN_CLEAR_M, raw_clear)
    return {"count": count, "seed": seed, "clear_m": clear_m}


def validate_walkers_payload(payload: dict, current_seed: int, default_clear_m: float, current_cross: float) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("walkers payload must be a JSON object")
    if "count" not in payload:
        raise ValueError("count is required")
    count = _int_range(payload["count"], "count", 0, MAX_WALKERS)
    seed = current_seed if payload.get("seed") is None else _int_range(payload["seed"], "seed", 0, 2**31 - 1)
    raw_clear = default_clear_m if payload.get("clear_m") is None else _finite_float(payload["clear_m"], "clear_m", 0.0, MAX_CLEAR_M)
    clear_m = max(MIN_CLEAR_M, raw_clear)
    cross_factor = current_cross if payload.get("cross_factor") is None else _finite_float(
        payload["cross_factor"], "cross_factor", 0.0, 0.5
    )
    return {"count": count, "seed": seed, "clear_m": clear_m, "cross_factor": cross_factor}


def validate_event_payload(payload: dict) -> dict:
    """Strict whitelist validation for lightweight JSON-DSL event injection (ZERO eval/exec)."""
    return _validate_event_payload_core(
        payload,
        weather_validator=validate_weather_payload,
        weather_defaults=WEATHER_PRESETS["ClearNoon"],
    )


def validate_scenario_definition(payload: dict) -> dict:
    """Strict whitelist validation for custom single/multi-event scenario definitions (ZERO eval/exec)."""
    return _validate_scenario_definition_core(
        payload,
        weather_validator=validate_weather_payload,
        weather_defaults=WEATHER_PRESETS["ClearNoon"],
    )


def _build_carla_weather(carla, state: dict):
    """Build a fresh carla.WeatherParameters object without mutating CARLA singletons."""
    wp_cls = getattr(carla, "WeatherParameters", None)
    if wp_cls is None:
        return dict(state)
    try:
        wp = wp_cls()
    except Exception:
        wp = None
    if wp is None:
        return dict(state)

    preset_name = state.get("preset")
    base_preset = getattr(wp_cls, preset_name, None) if isinstance(preset_name, str) else None
    if base_preset is not None and not isinstance(base_preset, (int, float)):
        for attr in (
            "cloudiness",
            "precipitation",
            "precipitation_deposits",
            "wind_intensity",
            "sun_azimuth_angle",
            "sun_altitude_angle",
            "fog_density",
            "fog_distance",
            "fog_falloff",
            "wetness",
            "scattering_intensity",
            "mie_scattering_scale",
            "rayleigh_scattering_scale",
            "dust_storm",
        ):
            if hasattr(base_preset, attr):
                try:
                    setattr(wp, attr, float(getattr(base_preset, attr)))
                except Exception:
                    pass

    for attr in WEATHER_FIELD_LIMITS:
        if attr in state:
            try:
                setattr(wp, attr, float(state[attr]))
            except Exception:
                pass
    return wp


class _ControlHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(3.0)
        return conn, addr


class LiveControlServer:
    """Thread-safe localhost HTTP command server + CARLA tick-loop applicator.

    Usage inside `eval/carla_run.py`:
        live = LiveControlServer(port=8767)
        try:
            # inside main synchronous tick loop (right after world.tick()):
            live.apply_pending(world, carla, ego, route, s_c, DT, client=client)
            live.update_telemetry_from_run(
                t=t, frame=frame, s_c=s_c, d_ax=d_ax, v=v, steer=steer, accel=accel,
                th=th, br=br, cdt=cdt, stop_state=(sm.state if sm else "DRIVE"),
                dbg=ctl.dbg, dbg_r25=ctl.dbg_r25,
            )
            # include live.dynamic_actors() or live.has_hazard(ego) in hazard/deliberate checks
        finally:
            live.cleanup(client=client, world=world, carla=carla)
    """

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        tm_port: int = DEFAULT_TM_PORT,
        default_clear_m: float = MIN_CLEAR_M,
        initial_weather: str | None = None,
        autostart: bool = True,
        log=print,
        stop3_no_traffic: bool = True,
        stop3_center_xy: tuple[float, float] = STOP3_CENTER_XY,
        stop3_corridor_xy: tuple[tuple[float, float], ...] = STOP3_CORRIDOR_XY,
    ):
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("LiveControlServer must bind to localhost (127.0.0.1) only")
        self.host = host
        self._requested_port = int(port)
        self.port = int(port)
        self.tm_port = int(tm_port)
        self.default_clear_m = max(MIN_CLEAR_M, float(default_clear_m))
        self._log = log
        self._stop3_no_traffic = bool(stop3_no_traffic)
        self._stop3_center_xy = (float(stop3_center_xy[0]), float(stop3_center_xy[1]))
        self._stop3_corridor_xy = tuple((float(px), float(py)) for px, py in stop3_corridor_xy)
        self._stop3_spawn_clear_m = float(STOP3_SPAWN_CLEAR_M)
        self._stop3_ego_guard_m = float(STOP3_EGO_GUARD_M)
        self._stop3_vehicle_clear_m = float(STOP3_VEHICLE_CLEAR_M)
        self._stop3_corridor_clear_m = float(STOP3_CORRIDOR_CLEAR_M)
        self._stop3_cleared_count = 0

        self._cmd_q: queue.Queue = queue.Queue(maxsize=128)
        self._status_lock = threading.Lock()
        self._httpd: _ControlHTTPServer | None = None
        self._thread: threading.Thread | None = None

        # Tick-loop state (mutated ONLY on the main CARLA tick thread)
        self._tick_count = 0
        self._last_tick_mono: float | None = None
        self._wall_fps_ema: float | None = None
        self._ctl_fps_ema: float | None = None
        self._prev_accel: float | None = None
        self._last_world = None
        self._last_carla = None
        self._last_client = None
        self._last_ego = None
        self._last_route = None
        self._last_s_c: float = 0.0

        # Weather & lighting state
        init_preset = initial_weather if (isinstance(initial_weather, str) and initial_weather in WEATHER_PRESETS) else "ClearNoon"
        self._weather: dict = dict(WEATHER_PRESETS[init_preset])
        init_night = bool(float(self._weather["sun_altitude_angle"]) < NIGHT_SUN_ALT_THRESHOLD)
        self._weather.update(
            preset=init_preset,
            low_reflection_rain=False,
            auto_night_lights=True,
            lights_mode="auto",
            is_night=init_night,
            lights_on=init_night,
        )

        # Dynamic actor tracking
        self._vehicles: list = []
        self._walkers: list = []
        self._controllers: list = []
        self._walker_to_ctrl: dict[int, object] = {}
        self._spawn_tick: dict[int, int] = {}   # CARLA 0.9.15 sync mode: is_alive stays False until next world.tick()
        self._pending_lights: list[dict] = []   # Re-apply headlights on tick N+1 once vehicle is registered
        self._pending_attach: list[dict] = []  # tick N -> attach controller at tick N+1
        self._pending_start: list[dict] = []   # tick N+1 -> start AI at tick N+2
        self._vehicles_target = 0
        self._walkers_target = 0
        self._npc_seed = 42
        self._clear_m = self.default_clear_m
        self._cross_factor = 0.2

        # Modular safe JSON-DSL event & custom scenario engine
        self._events = LiveEventEngine(
            register_spawn=self._register_spawn,
            is_alive=self._is_alive,
            destroy_actors=self._destroy_actors,
            apply_weather=self._apply_weather_cmd,
            set_vehicle_lights=self._apply_event_vehicle_lights,
            lights_on_fn=lambda: bool(self._weather.get("lights_on")),
            record_error=self._set_last_error,
            weather_validator=validate_weather_payload,
            weather_defaults=WEATHER_PRESETS["ClearNoon"],
        )
        # Preserve direct attribute aliases for backwards compatibility
        self._active_events = self._events.active_events
        self._recent_events = self._events.recent_events
        self._event_actors = self._events.event_actors
        self._overridden_tls = self._events.overridden_tls

        # Live FSD v15 telemetry snapshot (3-camera + VEH/PED TL + Korean RTOR + traffic law)
        self._telemetry: dict = {
            "sim_time_s": None,
            "frame": None,
            "s_m": None,
            "d_lat_m": None,
            "speed_mps": None,
            "speed_kmh": None,
            "v_tgt_mps": None,
            "steer_rad": None,
            "steer_deg": None,
            "accel_mps2": None,
            "jerk_mps3": None,
            "throttle": None,
            "brake": None,
            "brake_src": None,
            "accel_src": None,
            "stop_state": "DRIVE",
            "wp_cmd": "S",
            "wp_b": None,
            "wp_ms": None,
            "ctl_fps": None,
            "wall_fps": None,
            "tl": {"color": None, "distance_m": None, "confidence": None, "lost": None, "active": False},
            "ped_tl": {"color": None, "lost": None, "active": False},
            "rtor": {
                "state": None,
                "pause_s": 0.0,
                "pause_target_s": 3.05,
                "stop_dock_prio": False,
                "cross_n": 0,
                "cross_dist_m": None,
                "strict_2026": True,
                "full_stop_required": True,
                "law_ref": "KR_RTA_2026_SCHEDULE2",
            },
            "side_vision": {"pax_n": 0, "left_n": 0, "veto": False, "veto_reason": None, "cross_veh": False},
            "cameras": {"layout": "3cam_wide", "count": 3, "feeds": ["front", "left", "right_wide"]},
            "perception": {"vis_risk": 0.0, "adapt_risk": 0.0, "aux_seg_on": False, "lh_e": None},
            "law_compliance": {
                "veh_tl_rule": "CLEAR",
                "rtor_rule": "INACTIVE",
                "rtor_2026_strict": True,
                "rtor_full_stop_ok": True,
                "ped_yield": False,
                "side_safety": "CLEAR",
                "speed_ok": True,
                "lane_ok": None,
                "stop_dock_prio": False,
            },
            "bus_stop": {"front_dist_m": None, "front_conf": None, "right_dist_m": None, "right_conf": None, "state": "DRIVE"},
            "hazards": {"lead_dist_m": None, "ped_active": 0, "dynamic_vehicles": 0, "dynamic_walkers": 0},
        }
        self._last_error: str | None = None
        self._last_applied: dict | None = None
        self._status_snapshot: dict = {}
        self._refresh_status_snapshot()

        if autostart:
            self.start()

    # ------------------------------------------------------------------ HTTP server
    def start(self) -> int:
        if self._httpd is not None:
            return self.port
        srv_self = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _reply(self, code: int, body: dict):
                raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError, socket.timeout):
                    pass

            def _read_json(self) -> dict:
                clen_raw = self.headers.get("Content-Length", "0")
                try:
                    clen = int(clen_raw)
                except ValueError:
                    raise ValueError("invalid Content-Length")
                if clen < 0 or clen > MAX_BODY_BYTES:
                    raise OverflowError("request body too large")
                if clen == 0:
                    return {}
                raw = self.rfile.read(clen)
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON body must be an object")
                return obj

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == "/api/live/status":
                    return self._reply(200, srv_self.get_status())
                if path == "/api/env/scenarios":
                    return self._reply(200, {"ok": True, **srv_self.get_scenarios()})
                return self._reply(404, {"ok": False, "error": "not_found"})

            def do_POST(self):
                path = urlsplit(self.path).path
                try:
                    payload = self._read_json()
                except OverflowError:
                    return self._reply(413, {"ok": False, "error": "payload_too_large"})
                except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as e:
                    return self._reply(400, {"ok": False, "error": str(e)})

                try:
                    if path == "/api/env/weather":
                        accepted = srv_self.enqueue_weather(payload)
                    elif path == "/api/env/vehicles":
                        accepted = srv_self.enqueue_vehicles(payload)
                    elif path == "/api/env/walkers":
                        accepted = srv_self.enqueue_walkers(payload)
                    elif path == "/api/env/reset":
                        accepted = srv_self.enqueue_reset(payload)
                    elif path == "/api/env/event":
                        accepted = srv_self.enqueue_event(payload)
                    elif path == "/api/env/event/cancel":
                        accepted = srv_self.enqueue_cancel_event(payload)
                    elif path == "/api/env/event/plan":
                        plan = srv_self.plan_event(payload)
                        return self._reply(200, {"ok": True, "plan": plan})
                    elif path == "/api/env/scenarios":
                        res = srv_self.register_scenario(payload)
                        code = 202 if res.get("queued") else 201
                        return self._reply(code, {"ok": True, **res})
                    elif path == "/api/env/scenarios/trigger":
                        accepted = srv_self.enqueue_scenario_trigger(payload)
                    else:
                        return self._reply(404, {"ok": False, "error": "not_found"})
                except ValueError as e:
                    return self._reply(400, {"ok": False, "error": str(e)})
                except queue.Full:
                    return self._reply(503, {"ok": False, "error": "command_queue_full"})

                return self._reply(202, {"ok": True, "queued": True, **accepted})

            def do_PUT(self):
                self._reply(405, {"ok": False, "error": "method_not_allowed"})

            do_DELETE = do_PUT
            do_PATCH = do_PUT

        self._httpd = _ControlHTTPServer((self.host, self._requested_port), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
        self._thread.start()
        self._refresh_status_snapshot()
        self._log(f"  live_control HTTP server: http://{self.host}:{self.port}")
        return self.port

    def close(self):
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    stop = close

    # ------------------------------------------------------------------ Thread-safe command enqueueing
    def _enqueue(self, cmd: dict):
        self._cmd_q.put_nowait(cmd)

    def enqueue_weather(self, payload: dict) -> dict:
        with self._status_lock:
            cur = dict(self._status_snapshot.get("weather") or self._weather)
        spec = validate_weather_payload(payload, cur)
        self._enqueue({"kind": "weather", "spec": spec})
        return {"command": "weather", "spec": spec}

    def enqueue_vehicles(self, payload: dict) -> dict:
        with self._status_lock:
            npcs = self._status_snapshot.get("npcs") or {}
            seed = int(npcs.get("seed", self._npc_seed))
            clear_m = float(npcs.get("clear_m", self._clear_m))
        spec = validate_vehicles_payload(payload, seed, clear_m)
        self._enqueue({"kind": "vehicles", "spec": spec})
        return {"command": "vehicles", "spec": spec}

    def enqueue_walkers(self, payload: dict) -> dict:
        with self._status_lock:
            npcs = self._status_snapshot.get("npcs") or {}
            seed = int(npcs.get("seed", self._npc_seed))
            clear_m = float(npcs.get("clear_m", self._clear_m))
            cross = float(npcs.get("cross_factor", self._cross_factor))
        spec = validate_walkers_payload(payload, seed, clear_m, cross)
        self._enqueue({"kind": "walkers", "spec": spec})
        return {"command": "walkers", "spec": spec}

    def enqueue_reset(self, payload: dict | None = None) -> dict:
        payload = payload or {}
        preset = payload.get("preset", "ClearNoon")
        if not isinstance(preset, str) or preset not in WEATHER_PRESETS:
            raise ValueError(f"unsupported reset weather preset: {preset!r}")
        spec = {"preset": preset}
        self._enqueue({"kind": "reset", "spec": spec})
        return {"command": "reset", "spec": spec}

    def enqueue_event(self, payload: dict) -> dict:
        spec = validate_event_payload(payload)
        self._enqueue({"kind": "event", "spec": spec})
        return {"command": "event", "spec": spec}

    def enqueue_cancel_event(self, payload: dict | None = None) -> dict:
        payload = payload or {}
        if not isinstance(payload, dict):
            raise ValueError("cancel payload must be a JSON object")
        raw_id = payload.get("id")
        event_id = None if (raw_id is None or str(raw_id).strip() in ("", "*")) else str(raw_id).strip()[:48]
        spec = {"id": event_id}
        self._enqueue({"kind": "cancel_event", "spec": spec})
        return {"command": "cancel_event", "spec": spec}

    def plan_event(self, payload: dict) -> dict:
        """Validate and compute a dry-run execution plan without mutating CARLA."""
        spec = validate_event_payload(payload)
        with self._status_lock:
            route = self._last_route
            s_now = float(self._last_s_c)
        return plan_event_execution(spec, route=route, s_now=s_now)

    def get_scenarios(self) -> dict:
        with self._status_lock:
            return self._events.list_catalog()

    def register_scenario(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("scenario payload must be a JSON object")
        trigger_now = bool(payload.get("trigger_now", False))
        with self._status_lock:
            saved = self._events.register_custom_scenario(payload)
            self._status_snapshot.setdefault("events", {})["custom_scenarios"] = len(self._events.custom_scenarios)
        out = {"command": "register_scenario", "scenario": saved, "queued": False}
        if trigger_now:
            trig = self.enqueue_scenario_trigger({"id": saved["id"]})
            out["queued"] = True
            out["triggered"] = trig
        return out

    def enqueue_scenario_trigger(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("scenario trigger payload must be a JSON object")
        sid = payload.get("id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError("scenario id is required")
        with self._status_lock:
            meta, specs = self._events.resolve_scenario_events(sid.strip(), overrides=payload.get("overrides"))
        for spec in specs:
            self._enqueue({"kind": "event", "spec": spec})
        return {"command": "scenario_trigger", "scenario_id": meta["id"], "title": meta["title"], "events": specs}

    # ------------------------------------------------------------------ Status & Telemetry
    def get_status(self) -> dict:
        with self._status_lock:
            snap = copy.deepcopy(self._status_snapshot)
        snap["pending_commands"] = self._cmd_q.qsize()
        return snap

    def update_telemetry(self, **kwargs):
        """Update FSD HUD telemetry fields thread-safely (called from tick loop)."""
        nested_keys = ("tl", "ped_tl", "rtor", "side_vision", "cameras", "perception", "law_compliance", "bus_stop", "hazards")
        with self._status_lock:
            for k, v in kwargs.items():
                if k in nested_keys and isinstance(v, dict):
                    self._telemetry.setdefault(k, {}).update(v)
                else:
                    self._telemetry[k] = v
            self._status_snapshot["telemetry"] = copy.deepcopy(self._telemetry)

    def update_telemetry_from_run(
        self,
        *,
        t=None,
        frame=None,
        s_c=None,
        d_ax=None,
        v=None,
        steer=None,
        accel=None,
        th=None,
        br=None,
        cdt=None,
        dt: float = 0.05,
        stop_state: str = "DRIVE",
        dbg: dict | None = None,
        dbg_r25: dict | None = None,
    ):
        """Extract clean JSON-safe FSD telemetry from `carla_run.py` tick variables."""
        dbg = dbg or {}
        dbg_r25 = dbg_r25 or {}

        jerk = None
        if accel is not None:
            a_val = float(accel)
            if self._prev_accel is not None and dt and dt > 1e-4:
                jerk = round((a_val - self._prev_accel) / float(dt), 2)
            self._prev_accel = a_val

        if cdt is not None and float(cdt) > 1e-5:
            inst_fps = 1.0 / float(cdt)
            self._ctl_fps_ema = inst_fps if self._ctl_fps_ema is None else (0.85 * self._ctl_fps_ema + 0.15 * inst_fps)

        # Traffic light extraction (vehicle-TL state + distance + confidence)
        tl_raw = dbg.get("tl") if isinstance(dbg.get("tl"), dict) else {}
        tl_col = tl_raw.get("col")
        tl_lost = tl_raw.get("lost")
        tl_dist = tl_raw.get("d")
        tl_conf = tl_raw.get("conf")
        if tl_conf is None:
            for det in dbg.get("yolo_viz") or []:
                if isinstance(det, dict) and det.get("kind") == "tl":
                    if tl_conf is None or (det.get("score") or 0.0) > tl_conf:
                        tl_conf = det.get("score")
                        if tl_dist is None and det.get("Z") is not None:
                            tl_dist = det.get("Z")
                        if tl_col is None and det.get("color"):
                            tl_col = det.get("color")
        tl_active = bool(tl_col) and (tl_lost is None or int(tl_lost) < 10)

        # Pedestrian signal (cls 10) & Korean RTOR state extraction
        ped_tl_col = dbg_r25.get("tl_ped_col")
        if ped_tl_col is None:
            ped_tl_col = tl_raw.get("ped_col")
        ped_tl_lost = tl_raw.get("ped_lost")
        if ped_tl_col is None:
            for det in dbg.get("yolo_viz") or []:
                if isinstance(det, dict) and (det.get("kind") == "ped_tl" or str(det.get("cls") or "").upper() == "PED_TL"):
                    if det.get("color"):
                        ped_tl_col = det.get("color")
                        break
        ped_tl_active = bool(ped_tl_col) and (ped_tl_lost is None or int(ped_tl_lost) < 10)

        rtor_state = dbg_r25.get("tl_rtor_state")
        if rtor_state is None:
            rtor_state = tl_raw.get("rtor_state")
        rtor_pause_s = dbg_r25.get("tl_rtor_pause_s")
        if rtor_pause_s is None:
            rtor_pause_s = tl_raw.get("rtor_pause_s", 0.0)
        stop_dock_prio = bool(dbg_r25.get("tl_stop_dock_prio", tl_raw.get("stop_dock_prio", False)))

        # 3-camera side-vision telemetry (unified right_wide boarding + left passing/cross traffic)
        sv_raw = dbg.get("side_vision") if isinstance(dbg.get("side_vision"), dict) else {}
        rtor_cross_boxes = dbg.get("rtor_cross_boxes")
        if rtor_cross_boxes is None:
            rtor_cross_boxes = tl_raw.get("cross_veh_boxes")
        cross_n = dbg_r25.get("tl_rtor_cross_n")
        if cross_n is None:
            cross_n = len(rtor_cross_boxes) if isinstance(rtor_cross_boxes, (list, tuple)) else int(sv_raw.get("cross_n", 0))
        cross_dist = dbg_r25.get("tl_rtor_cross_dist")
        if cross_dist is None and isinstance(rtor_cross_boxes, (list, tuple)) and rtor_cross_boxes:
            dists = [b.get("dist_est_m") for b in rtor_cross_boxes if isinstance(b, dict) and b.get("dist_est_m") is not None]
            cross_dist = min(dists) if dists else None
        sv_pax_n = int(sv_raw.get("pax_n", len(sv_raw.get("pax_boxes") or ())))
        sv_left_n = int(sv_raw.get("left_n", len(sv_raw.get("left_boxes") or ())))
        sv_veto = bool(sv_raw.get("veto", False))
        sv_reason = sv_raw.get("veto_reason")
        sv_cross_veh = bool(sv_raw.get("cross_veh", False) or int(cross_n or 0) > 0 or rtor_state == "HOLD_CROSS_VEH")

        # wp_head uncertainty b (supports both wp_b_eff from allweather stack and wp_b2s baseline)
        wp_b = dbg_r25.get("wp_b_eff")
        if wp_b is None:
            wp_b = dbg_r25.get("wp_b2s")
        if wp_b is None:
            wp_b = dbg.get("wp_b")

        # Bus stop detection telemetry (front + unified right_wide)
        sfd = dbg.get("stop_front_det") if isinstance(dbg.get("stop_front_det"), dict) else {}
        srd = dbg.get("stop_right_det") if isinstance(dbg.get("stop_right_det"), dict) else {}

        # Lead & pedestrian cues
        lead = dbg.get("lead")
        lead_dist = getattr(lead, "Z", None) if lead is not None else None
        if lead_dist is None and isinstance(lead, dict):
            lead_dist = lead.get("Z")
        ped_active = sum(1 for item in (dbg.get("ped_info") or []) if len(item) >= 2 and bool(item[1]))

        v_mps = None if v is None else float(v)
        v_kmh = None if v_mps is None else round(v_mps * 3.6, 1)
        st_rad = None if steer is None else float(steer)
        d_lat_val = None if d_ax is None else round(float(d_ax), 3)

        # 2026 Korean Road Traffic Act [Schedule 2] strict full-stop RTOR target duration
        rtor_target_raw = dbg_r25.get("tl_rtor_target_s")
        if rtor_target_raw is None:
            rtor_target_raw = tl_raw.get("rtor_target_s")
        ped_col_low = str(ped_tl_col).lower() if (ped_tl_active and ped_tl_col) else None
        if rtor_target_raw is not None:
            rtor_pause_target_s = round(float(rtor_target_raw), 2)
        elif rtor_state in ("PAUSE_PED_RED", "GO_AFTER_PAUSE"):
            rtor_pause_target_s = 1.55
        elif rtor_state in ("PAUSE_3S", "GO_AFTER_3S"):
            rtor_pause_target_s = 3.05
        elif rtor_state == "HOLD_CROSS_VEH" and ped_col_low == "red":
            rtor_pause_target_s = 1.55
        else:
            rtor_pause_target_s = 3.05

        # Traffic-law compliance status badges for dashboard presentation
        tl_col_low = str(tl_col).lower() if (tl_active and tl_col) else None
        if rtor_state in ("PAUSE_PED_RED", "PAUSE_3S"):
            veh_tl_rule = "RTOR_FULL_STOP"
        elif rtor_state in ("HOLD_PED", "HOLD_CROSS_VEH"):
            veh_tl_rule = "RTOR_HOLD"
        elif rtor_state in ("GO_AFTER_PAUSE", "GO_AFTER_3S"):
            veh_tl_rule = "RTOR_PROCEED"
        elif tl_col_low == "red":
            veh_tl_rule = "RTOR_ACTIVE" if rtor_state else "STOP_RED"
        elif tl_col_low == "yellow":
            veh_tl_rule = "CAUTION_YELLOW"
        elif tl_col_low == "green":
            veh_tl_rule = "PROCEED_GREEN"
        else:
            veh_tl_rule = "CLEAR"
        rtor_full_stop_ok = (rtor_state != "GO_PED_RED")

        if sv_cross_veh:
            side_safety = "CROSS_TRAFFIC"
        elif sv_veto and sv_reason:
            side_safety = str(sv_reason).upper()
        elif sv_pax_n > 0:
            side_safety = "PAX_BOARDING"
        elif sv_left_n > 0:
            side_safety = "LEFT_PASSING"
        else:
            side_safety = "CLEAR"

        vis_risk = dbg.get("vis_risk", dbg_r25.get("vis_risk", 0.0))
        adapt_risk = dbg.get("adapt_risk", dbg_r25.get("adapt_risk", 0.0))
        aux_seg_on = bool(dbg.get("aux_seg_on", dbg_r25.get("aux_seg_on", False)))
        lh_e = dbg_r25.get("lh_e")

        self.update_telemetry(
            sim_time_s=None if t is None else round(float(t), 2),
            frame=None if frame is None else int(frame),
            s_m=None if s_c is None else round(float(s_c), 1),
            d_lat_m=d_lat_val,
            speed_mps=None if v_mps is None else round(v_mps, 2),
            speed_kmh=v_kmh,
            v_tgt_mps=None if dbg.get("v_tgt") is None else round(float(dbg["v_tgt"]), 2),
            steer_rad=None if st_rad is None else round(st_rad, 3),
            steer_deg=None if st_rad is None else round(math.degrees(st_rad), 1),
            accel_mps2=None if accel is None else round(float(accel), 2),
            jerk_mps3=jerk,
            throttle=None if th is None else round(float(th), 3),
            brake=None if br is None else round(float(br), 3),
            brake_src=dbg.get("brake_src"),
            accel_src=dbg.get("accel_src"),
            stop_state=str(stop_state or "DRIVE"),
            wp_cmd=str(dbg_r25.get("wp_cmd", "S")),
            wp_b=None if wp_b is None else round(float(wp_b), 3),
            wp_ms=None if dbg_r25.get("wp_ms") is None else round(float(dbg_r25["wp_ms"]), 1),
            ctl_fps=None if self._ctl_fps_ema is None else round(self._ctl_fps_ema, 1),
            wall_fps=None if self._wall_fps_ema is None else round(self._wall_fps_ema, 1),
            tl={
                "color": str(tl_col).lower() if tl_col else None,
                "distance_m": None if tl_dist is None else round(float(tl_dist), 1),
                "confidence": None if tl_conf is None else round(float(tl_conf), 3),
                "lost": None if tl_lost is None else int(tl_lost),
                "active": tl_active,
            },
            ped_tl={
                "color": str(ped_tl_col).lower() if ped_tl_col else None,
                "lost": None if ped_tl_lost is None else int(ped_tl_lost),
                "active": ped_tl_active,
            },
            rtor={
                "state": str(rtor_state) if rtor_state else None,
                "pause_s": round(float(rtor_pause_s or 0.0), 2),
                "pause_target_s": rtor_pause_target_s,
                "stop_dock_prio": stop_dock_prio,
                "cross_n": int(cross_n or 0),
                "cross_dist_m": None if cross_dist is None else round(float(cross_dist), 1),
                "strict_2026": True,
                "full_stop_required": True,
                "law_ref": "KR_RTA_2026_SCHEDULE2",
            },
            side_vision={
                "pax_n": sv_pax_n,
                "left_n": sv_left_n,
                "veto": sv_veto,
                "veto_reason": sv_reason,
                "cross_veh": sv_cross_veh,
                "cross_n": int(cross_n or 0),
                "cross_dist_m": None if cross_dist is None else round(float(cross_dist), 1),
            },
            cameras={"layout": "3cam_wide", "count": 3, "feeds": ["front", "left", "right_wide"]},
            perception={
                "vis_risk": round(float(vis_risk or 0.0), 3),
                "adapt_risk": round(float(adapt_risk or 0.0), 3),
                "aux_seg_on": aux_seg_on,
                "lh_e": None if lh_e is None else round(float(lh_e), 3),
            },
            law_compliance={
                "veh_tl_rule": veh_tl_rule,
                "rtor_rule": str(rtor_state) if rtor_state else "INACTIVE",
                "rtor_2026_strict": True,
                "rtor_full_stop_ok": rtor_full_stop_ok,
                "ped_yield": bool(dbg.get("brake_src") == "ped" or rtor_state == "HOLD_PED" or ped_active > 0),
                "side_safety": side_safety,
                "speed_ok": True if v_kmh is None else bool(v_kmh <= 50.0),
                "lane_ok": None if d_lat_val is None else bool(abs(d_lat_val) <= 1.25),
                "stop_dock_prio": stop_dock_prio,
            },
            bus_stop={
                "front_dist_m": None if sfd.get("dist_m") is None else round(float(sfd["dist_m"]), 1),
                "front_conf": None if sfd.get("conf") is None else round(float(sfd["conf"]), 3),
                "right_dist_m": None if srd.get("dist_m") is None else round(float(srd["dist_m"]), 1),
                "right_conf": None if srd.get("conf") is None else round(float(srd["conf"]), 3),
                "state": str(stop_state or "DRIVE"),
            },
            hazards={
                "lead_dist_m": None if lead_dist is None else round(float(lead_dist), 1),
                "ped_active": int(ped_active),
                "dynamic_vehicles": len(self._vehicles),
                "dynamic_walkers": len(self._walkers),
            },
        )

    def _refresh_status_snapshot(self):
        with self._status_lock:
            self._telemetry["hazards"]["dynamic_vehicles"] = len(self._vehicles)
            self._telemetry["hazards"]["dynamic_walkers"] = len(self._walkers)
            self._telemetry["wall_fps"] = None if self._wall_fps_ema is None else round(self._wall_fps_ema, 1)
            self._status_snapshot = {
                "ok": True,
                "enabled": True,
                "host": self.host,
                "port": self.port,
                "tick_count": self._tick_count,
                "weather": dict(self._weather),
                "npcs": {
                    "vehicles": len(self._vehicles),
                    "vehicles_target": self._vehicles_target,
                    "walkers": len(self._walkers),
                    "walkers_target": self._walkers_target,
                    "walkers_pending_attach": len(self._pending_attach),
                    "walkers_pending_start": len(self._pending_start),
                    "seed": self._npc_seed,
                    "clear_m": self._clear_m,
                    "cross_factor": self._cross_factor,
                    "stop3_no_traffic": self._stop3_no_traffic,
                    "stop3_cleared": self._stop3_cleared_count,
                },
                "events": {
                    "active": [
                        {
                            "id": ev["id"],
                            "title": ev["title"],
                            "type": ev["action"]["type"],
                            "state": ev["state"],
                            "actors": len(ev.get("actors") or ()),
                            "s_target": round(ev["s_target"], 1) if ev.get("s_target") is not None else None,
                        }
                        for ev in self._active_events
                    ],
                    "recent": list(self._recent_events[-10:]),
                    "supported_actions": list(ALLOWED_EVENT_ACTIONS),
                    "custom_scenarios": len(self._events.custom_scenarios),
                },
                "telemetry": copy.deepcopy(self._telemetry),
                "last_error": self._last_error,
                "last_applied": copy.deepcopy(self._last_applied),
            }

    # ------------------------------------------------------------------ Actor helpers
    def _set_last_error(self, msg: str):
        self._last_error = msg

    def _apply_event_vehicle_lights(self, actor, carla, enable: bool):
        _set_vehicle_lights(actor, carla, enable, alive_fn=self._is_alive)
        if enable:
            self._pending_lights.append({"actor": actor, "spawn_tick": self._tick_count})
    def _register_spawn(self, actor):
        if actor is not None:
            self._spawn_tick[getattr(actor, "id", id(actor))] = self._tick_count

    def _is_alive(self, actor) -> bool:
        if actor is None:
            return False
        aid = getattr(actor, "id", id(actor))
        sp = self._spawn_tick.get(aid)
        if sp is not None and (self._tick_count - sp) < SYNC_SPAWN_GRACE_TICKS:
            return True
        return _actor_alive(actor)

    def _prune_dead(self):
        self._vehicles = [a for a in self._vehicles if self._is_alive(a)]
        alive_walkers = []
        alive_wids = set()
        for w in self._walkers:
            if self._is_alive(w):
                alive_walkers.append(w)
                alive_wids.add(getattr(w, "id", id(w)))
        self._walkers = alive_walkers
        self._controllers = [c for c in self._controllers if self._is_alive(c)]
        self._walker_to_ctrl = {wid: c for wid, c in self._walker_to_ctrl.items() if wid in alive_wids and self._is_alive(c)}
        self._event_actors[:] = [a for a in self._event_actors if self._is_alive(a)]
        tracked_ids = {
            getattr(a, "id", id(a))
            for a in (self._vehicles + self._walkers + self._controllers + self._event_actors)
        }
        for aid in list(self._spawn_tick):
            if aid not in tracked_ids or (self._tick_count - self._spawn_tick[aid]) >= SYNC_SPAWN_GRACE_TICKS:
                self._spawn_tick.pop(aid, None)

    def dynamic_actors(self) -> list:
        """Return all alive dynamically spawned physical actors (vehicles, walkers, event actors)."""
        self._prune_dead()
        out = []
        seen = set()
        for a in self._vehicles + self._walkers + self._event_actors:
            aid = getattr(a, "id", id(a))
            if aid not in seen:
                seen.add(aid)
                out.append(a)
        return out

    def has_hazard(self, ego, lead_dist_m: float = 60.0, ped_dist_m: float = 50.0) -> tuple[bool, bool, bool]:
        """Return `(lead_haz, ped_haz, occ_haz)` for dynamically spawned actors near ego."""
        if ego is None:
            return False, False, False
        try:
            tf = ego.get_transform()
            ex, ey = tf.location.x, tf.location.y
            yaw = math.radians(tf.rotation.yaw)
            c, s = math.cos(yaw), math.sin(yaw)
        except Exception:
            return False, False, False

        lead_haz = False
        ped_haz = False
        occ_haz = False
        for a in self.dynamic_actors():
            try:
                loc = a.get_location()
                dx0, dy0 = loc.x - ex, loc.y - ey
                dx = c * dx0 + s * dy0
                dy = -s * dx0 + c * dy0
                tid = str(getattr(a, "type_id", ""))
                if tid.startswith("walker"):
                    if -2.0 < dx < ped_dist_m and abs(dy) < 8.5:
                        ped_haz = True
                elif tid.startswith("vehicle"):
                    if 0.0 < dx < lead_dist_m and abs(dy) < 4.5:
                        lead_haz = True
                    vel = a.get_velocity() if hasattr(a, "get_velocity") else None
                    spd = math.hypot(vel.x, vel.y) if vel is not None else 0.0
                    if spd < 0.5 and -5.0 < dx < 50.0 and abs(dy) < 6.0:
                        occ_haz = True
            except Exception:
                continue
        return lead_haz, ped_haz, occ_haz

    def _clear_points(self, ego, route, s_c) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        if ego is not None:
            try:
                tf = ego.get_transform()
                pts.append((float(tf.location.x), float(tf.location.y)))
                if route is None or s_c is None:
                    yaw = math.radians(tf.rotation.yaw)
                    for d in (15.0, 30.0, 45.0):
                        pts.append((tf.location.x + d * math.cos(yaw), tf.location.y + d * math.sin(yaw)))
            except Exception:
                pass
        if route is not None and s_c is not None:
            for d in (15.0, 30.0, 45.0, 60.0):
                try:
                    px, py, _ = route.pose(float(s_c) + d)
                    pts.append((float(px), float(py)))
                except Exception:
                    pass
        return pts

    def _is_in_stop3_spawn_zone(self, loc) -> bool:
        """True if candidate spawn location lies within the Stop 3 no-traffic corridor."""
        if not self._stop3_no_traffic or loc is None:
            return False
        return not _far(loc, self._stop3_corridor_xy, self._stop3_spawn_clear_m)

    def _ego_in_stop3_corridor(self, ego) -> bool:
        """True when ego bus is within the Stop 3 approach/dwell/departure guard zone."""
        if not self._stop3_no_traffic or ego is None:
            return False
        try:
            loc = ego.get_location() if hasattr(ego, "get_location") else ego.get_transform().location
            ex, ey = float(loc.x), float(loc.y)
        except Exception:
            return False
        if math.hypot(ex - self._stop3_center_xy[0], ey - self._stop3_center_xy[1]) <= self._stop3_ego_guard_m:
            return True
        return _min_dist_to_points(ex, ey, self._stop3_corridor_xy) <= 20.0

    def _enforce_stop3_no_traffic(self, ego, client=None, carla=None) -> int:
        """Per-tick maintenance (zero world.tick()): clear managed NPC vehicles near Stop 3 while ego passes Stop 3."""
        if not self._stop3_no_traffic or not self._vehicles or not self._ego_in_stop3_corridor(ego):
            return 0
        ego_id = getattr(ego, "id", id(ego)) if ego is not None else None
        cx, cy = self._stop3_center_xy
        keep = []
        to_clear = []
        for v in self._vehicles:
            if v is ego or (ego_id is not None and getattr(v, "id", id(v)) == ego_id):
                keep.append(v)
                continue
            if not self._is_alive(v):
                continue
            try:
                vloc = v.get_location() if hasattr(v, "get_location") else v.get_transform().location
                vx, vy = float(vloc.x), float(vloc.y)
            except Exception:
                keep.append(v)
                continue
            near_center = math.hypot(vx - cx, vy - cy) <= self._stop3_vehicle_clear_m
            near_corridor = _min_dist_to_points(vx, vy, self._stop3_corridor_xy) <= self._stop3_corridor_clear_m
            if near_center or near_corridor:
                to_clear.append(v)
            else:
                keep.append(v)
        if to_clear:
            self._vehicles = keep
            self._destroy_actors(list(reversed(to_clear)), client=client, carla=carla)
            self._stop3_cleared_count += len(to_clear)
        return len(to_clear)

    def _destroy_actors(self, actors: list, client=None, carla=None):
        if not actors:
            return
        gone_ids = {getattr(x, "id", id(x)) for x in actors}
        for aid in gone_ids:
            self._spawn_tick.pop(aid, None)
        if self._pending_lights:
            self._pending_lights = [it for it in self._pending_lights if getattr(it["actor"], "id", id(it["actor"])) not in gone_ids]
        client = client or self._last_client
        carla = carla or self._last_carla
        if client is not None and carla is not None and hasattr(client, "apply_batch") and hasattr(carla, "command"):
            try:
                client.apply_batch([carla.command.DestroyActor(x) for x in actors])
                return
            except Exception:
                pass
        for x in actors:
            try:
                if hasattr(x, "destroy"):
                    x.destroy()
            except Exception:
                pass

    # ------------------------------------------------------------------ Command execution (tick thread ONLY)
    def _apply_weather_cmd(self, world, carla, ego, spec: dict):
        wp = _build_carla_weather(carla, spec)
        if hasattr(world, "set_weather"):
            world.set_weather(wp)

        is_night = bool(float(spec["sun_altitude_angle"]) < NIGHT_SUN_ALT_THRESHOLD)
        lights_mode = spec.get("lights_mode", "auto")
        if lights_mode == "on":
            want_lights = True
        elif lights_mode == "off":
            want_lights = False
        else:
            want_lights = bool(spec.get("auto_night_lights", True) and is_night)

        apply_night_lighting(
            world, carla, ego=ego, vehicles=self._vehicles + self._event_actors, enable=want_lights, alive_fn=self._is_alive
        )
        self._weather = dict(spec)
        self._weather["is_night"] = is_night
        self._weather["lights_on"] = want_lights
        self._last_applied = {"command": "weather", "preset": self._weather["preset"], "lights_on": want_lights}

    def _apply_vehicles_cmd(self, world, carla, ego, route, s_c, client, spec: dict):
        self._prune_dead()
        target = int(spec["count"])
        seed = int(spec["seed"])
        clear_m = max(MIN_CLEAR_M, float(spec["clear_m"]))
        self._vehicles_target = target
        self._npc_seed = seed
        self._clear_m = clear_m

        cur = len(self._vehicles)
        if target < cur:
            remove = self._vehicles[target:]
            self._vehicles = self._vehicles[:target]
            self._destroy_actors(list(reversed(remove)), client=client, carla=carla)
            self._last_applied = {"command": "vehicles", "count": len(self._vehicles), "target": target}
            return

        need = target - cur
        if need <= 0:
            self._last_applied = {"command": "vehicles", "count": len(self._vehicles), "target": target}
            return

        rng = random.Random(seed + self._tick_count)
        if client is not None and hasattr(client, "get_trafficmanager"):
            try:
                tm = client.get_trafficmanager(self.tm_port)
                if hasattr(tm, "set_random_device_seed"):
                    tm.set_random_device_seed(seed)
            except Exception:
                pass

        clear_pts = self._clear_points(ego, route, s_c)
        # Also keep clear of already-spawned dynamic vehicles so spawn points don't collide
        for v in self._vehicles:
            try:
                l = v.get_location()
                clear_pts.append((float(l.x), float(l.y)))
            except Exception:
                pass

        bpl = world.get_blueprint_library()
        cmap = world.get_map()
        sps = [
            sp for sp in cmap.get_spawn_points()
            if _far(sp.location, clear_pts, clear_m) and not self._is_in_stop3_spawn_zone(sp.location)
        ]
        rng.shuffle(sps)

        vids = []
        for bid in _bp_ids(bpl, "vehicle.*"):
            bp = bpl.find(bid)
            try:
                if bp.has_attribute("number_of_wheels"):
                    attr = bp.get_attribute("number_of_wheels")
                    nwheels = int(attr.as_int()) if hasattr(attr, "as_int") else int(attr)
                    if nwheels != 4:
                        continue
            except Exception:
                pass
            vids.append(bid)

        spawned = 0
        if vids:
            for sp in sps:
                if spawned >= need:
                    break
                bp = bpl.find(rng.choice(vids))
                if bp.has_attribute("role_name"):
                    bp.set_attribute("role_name", "npc")
                actor = world.try_spawn_actor(bp, sp)
                if actor is None:
                    continue
                self._register_spawn(actor)
                if hasattr(actor, "set_autopilot"):
                    try:
                        actor.set_autopilot(True, self.tm_port)
                    except TypeError:
                        actor.set_autopilot(True)
                if self._weather.get("lights_on"):
                    _set_vehicle_lights(actor, carla, True, alive_fn=self._is_alive)
                    self._pending_lights.append({"actor": actor, "spawn_tick": self._tick_count})
                self._vehicles.append(actor)
                spawned += 1

        self._last_applied = {
            "command": "vehicles",
            "spawned": spawned,
            "count": len(self._vehicles),
            "target": target,
            "clear_m": clear_m,
        }

    def _apply_walkers_cmd(self, world, carla, ego, route, s_c, client, spec: dict):
        self._prune_dead()
        target = int(spec["count"])
        seed = int(spec["seed"])
        clear_m = max(MIN_CLEAR_M, float(spec["clear_m"]))
        cross_factor = float(spec["cross_factor"])
        self._walkers_target = target
        self._npc_seed = seed
        self._clear_m = clear_m
        self._cross_factor = cross_factor

        cur = len(self._walkers)
        if target < cur:
            remove_walkers = self._walkers[target:]
            self._walkers = self._walkers[:target]
            remove_ids = {getattr(w, "id", id(w)) for w in remove_walkers}
            self._pending_attach = [item for item in self._pending_attach if getattr(item["walker"], "id", id(item["walker"])) not in remove_ids]
            self._pending_start = [item for item in self._pending_start if getattr(item["walker"], "id", id(item["walker"])) not in remove_ids]
            ctrls_to_destroy = []
            for w in reversed(remove_walkers):
                wid = getattr(w, "id", id(w))
                ctrl = self._walker_to_ctrl.pop(wid, None)
                if ctrl is not None:
                    try:
                        ctrl.stop()
                    except Exception:
                        pass
                    if ctrl in self._controllers:
                        self._controllers.remove(ctrl)
                    ctrls_to_destroy.append(ctrl)
            self._destroy_actors(ctrls_to_destroy + list(reversed(remove_walkers)), client=client, carla=carla)
            self._last_applied = {"command": "walkers", "count": len(self._walkers), "target": target}
            return

        need = target - cur
        if need <= 0:
            if hasattr(world, "set_pedestrians_cross_factor"):
                try:
                    world.set_pedestrians_cross_factor(cross_factor)
                except Exception:
                    pass
            self._last_applied = {"command": "walkers", "count": len(self._walkers), "target": target}
            return

        if hasattr(world, "set_pedestrians_seed"):
            try:
                world.set_pedestrians_seed(seed)
            except Exception:
                pass
        rng = random.Random(seed + self._tick_count)
        clear_pts = self._clear_points(ego, route, s_c)
        bpl = world.get_blueprint_library()
        wids = _bp_ids(bpl, "walker.pedestrian.*")

        spawned = 0
        tries = 0
        max_tries = max(16, 6 * need)
        while spawned < need and tries < max_tries and wids:
            tries += 1
            loc = world.get_random_location_from_navigation() if hasattr(world, "get_random_location_from_navigation") else None
            if loc is None or not _far(loc, clear_pts, clear_m):
                continue
            bp = bpl.find(rng.choice(wids))
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            w = world.try_spawn_actor(bp, carla.Transform(loc))
            if w is None:
                continue
            self._register_spawn(w)
            self._walkers.append(w)
            self._pending_attach.append({
                "walker": w,
                "spawn_tick": self._tick_count,
                "speed": 1.0 + 0.6 * rng.random(),
            })
            spawned += 1

        self._last_applied = {
            "command": "walkers",
            "spawned": spawned,
            "count": len(self._walkers),
            "target": target,
            "pending_attach": len(self._pending_attach),
            "clear_m": clear_m,
        }

    def _advance_walker_state_machine(self, world, carla):
        """2-tick walker AI startup state machine (never calls world.tick()).

        Tick N   : walker spawned -> queued in _pending_attach (spawn_tick = N)
        Tick N+1 : attach controller.ai.walker -> queued in _pending_start (attach_tick = N+1)
        Tick N+2 : set_pedestrians_cross_factor + start() + go_to_location() + set_max_speed()
        """
        # Stage 2 (Tick N+2): start controllers attached on an earlier tick
        still_waiting_start = []
        started_any = False
        for item in self._pending_start:
            if self._tick_count < item["attach_tick"] + 1:
                still_waiting_start.append(item)
                continue
            w = item["walker"]
            ctrl = item["controller"]
            if not self._is_alive(w) or not self._is_alive(ctrl):
                continue
            if not started_any and hasattr(world, "set_pedestrians_cross_factor"):
                try:
                    world.set_pedestrians_cross_factor(self._cross_factor)
                except Exception:
                    pass
                started_any = True
            try:
                ctrl.start()
                dst = world.get_random_location_from_navigation() if hasattr(world, "get_random_location_from_navigation") else None
                if dst is not None and hasattr(ctrl, "go_to_location"):
                    ctrl.go_to_location(dst)
                if hasattr(ctrl, "set_max_speed"):
                    ctrl.set_max_speed(float(item["speed"]))
            except Exception as e:
                self._last_error = f"walker_start: {type(e).__name__}: {e}"
        self._pending_start = still_waiting_start

        # Stage 1 (Tick N+1): attach controller.ai.walker to walkers spawned on an earlier tick
        if self._pending_attach:
            bpl = world.get_blueprint_library()
            cbp = bpl.find("controller.ai.walker")
            still_waiting_attach = []
            for item in self._pending_attach:
                if self._tick_count < item["spawn_tick"] + 1:
                    still_waiting_attach.append(item)
                    continue
                w = item["walker"]
                if not self._is_alive(w):
                    continue
                try:
                    ctrl = world.try_spawn_actor(cbp, carla.Transform(), attach_to=w)
                    if ctrl is None:
                        ctrl = world.spawn_actor(cbp, carla.Transform(), attach_to=w)
                except Exception as e:
                    self._last_error = f"walker_attach: {type(e).__name__}: {e}"
                    continue
                if ctrl is not None:
                    self._register_spawn(ctrl)
                    self._controllers.append(ctrl)
                    self._walker_to_ctrl[getattr(w, "id", id(w))] = ctrl
                    self._pending_start.append({
                        "walker": w,
                        "controller": ctrl,
                        "attach_tick": self._tick_count,
                        "speed": item["speed"],
                    })
            self._pending_attach = still_waiting_attach

    # ------------------------------------------------------------------ Lightweight Safe JSON-DSL Events (delegated to live_events.LiveEventEngine)
    def _enqueue_active_event(self, world, carla, ego, route, s_c, spec: dict):
        self._last_applied = self._events.enqueue_active(world, carla, ego, route, s_c, spec)

    def _finish_event(self, ev: dict, status: str, client=None, carla=None):
        self._events.finish_event(ev, status, client=client, carla=carla)

    def _unfreeze_tls(self, expired_only: bool = False, dt: float = 0.0):
        self._events.unfreeze_tls(expired_only=expired_only, dt=dt)

    def _step_events(self, world, carla, ego, route, s_c, dt: float, client=None):
        self._events.step(world, carla, ego, route, s_c, dt, client=client)

    def _apply_reset_cmd(self, world, carla, ego, client, spec: dict):
        self._events.reset_all(client=client, carla=carla)
        self._pending_attach.clear()
        self._pending_start.clear()
        self._pending_lights.clear()
        self._spawn_tick.clear()

        for ctrl in self._controllers:
            try:
                ctrl.stop()
            except Exception:
                pass
        to_destroy = list(self._controllers) + list(self._walkers) + list(self._vehicles)
        self._controllers.clear()
        self._walkers.clear()
        self._vehicles.clear()
        self._walker_to_ctrl.clear()
        self._vehicles_target = 0
        self._walkers_target = 0
        self._stop3_cleared_count = 0
        self._destroy_actors(to_destroy, client=client, carla=carla)

        preset = spec.get("preset", "ClearNoon")
        wspec = validate_weather_payload(
            {"preset": preset, "low_reflection_rain": False, "auto_night_lights": True},
            WEATHER_PRESETS["ClearNoon"],
        )
        self._apply_weather_cmd(world, carla, ego, wspec)
        self._last_applied = {"command": "reset", "preset": preset}

    # ------------------------------------------------------------------ Main Tick Hook & Cleanup
    def apply_pending(self, world, carla, ego, route, s_c, dt, client=None, telemetry: dict | None = None) -> dict:
        """Called once per synchronous tick inside `eval/carla_run.py`.

        Never calls `world.tick()`. Advances the 2-tick walker controller state machine,
        applies all queued HTTP environment commands, steps lightweight JSON-DSL events,
        and publishes the thread-safe status snapshot.
        """
        now = time.monotonic()
        if self._last_tick_mono is not None:
            wall_dt = now - self._last_tick_mono
            if wall_dt > 1e-4:
                inst = 1.0 / wall_dt
                self._wall_fps_ema = inst if self._wall_fps_ema is None else (0.85 * self._wall_fps_ema + 0.15 * inst)
        self._last_tick_mono = now

        self._tick_count += 1
        self._last_world = world
        self._last_carla = carla
        if client is not None:
            self._last_client = client
        self._last_ego = ego
        with self._status_lock:
            self._last_route = route
            if s_c is not None:
                self._last_s_c = float(s_c)

        # 1) Drain queued HTTP commands first (so scale-down / reset cancels pending walkers before attach)
        applied = 0
        while True:
            try:
                cmd = self._cmd_q.get_nowait()
            except queue.Empty:
                break
            kind = cmd.get("kind")
            spec = cmd.get("spec") or {}
            try:
                if kind == "weather":
                    self._apply_weather_cmd(world, carla, ego, spec)
                elif kind == "vehicles":
                    self._apply_vehicles_cmd(world, carla, ego, route, s_c, client, spec)
                elif kind == "walkers":
                    self._apply_walkers_cmd(world, carla, ego, route, s_c, client, spec)
                elif kind == "reset":
                    self._apply_reset_cmd(world, carla, ego, client, spec)
                elif kind == "event":
                    self._enqueue_active_event(world, carla, ego, route, s_c, spec)
                elif kind == "cancel_event":
                    n_can = self._events.cancel_events(spec.get("id"), client=client, carla=carla)
                    self._last_applied = {"command": "cancel_event", "id": spec.get("id"), "cancelled": n_can}
                applied += 1
                self._last_error = None
            except Exception as e:
                self._last_error = f"{kind}: {type(e).__name__}: {e}"

        # 2) Advance 2-tick walker AI startup state machine (strictly uses prior-tick timestamps)
        self._advance_walker_state_machine(world, carla)

        # 2b) Re-apply vehicle headlights on tick N+1 once CARLA sync-mode spawn has registered
        if self._pending_lights:
            still_lights = []
            want_lights = bool(self._weather.get("lights_on"))
            for item in self._pending_lights:
                if self._tick_count < item["spawn_tick"] + 1:
                    still_lights.append(item)
                    continue
                _set_vehicle_lights(item["actor"], carla, want_lights, alive_fn=self._is_alive)
            self._pending_lights = still_lights

        # 2c) Stop 3 no-traffic zone maintenance: clear managed NPC vehicles near Stop 3 while ego is in Stop 3 corridor
        stop3_cleared = self._enforce_stop3_no_traffic(ego, client=client, carla=carla)

        # 3) Step active JSON-DSL events
        self._step_events(world, carla, ego, route, s_c, float(dt), client=client)

        # 4) Optional telemetry update
        if isinstance(telemetry, dict):
            self.update_telemetry(**telemetry)

        self._prune_dead()
        self._refresh_status_snapshot()
        return {
            "applied": applied,
            "dynamic_vehicles": len(self._vehicles),
            "dynamic_walkers": len(self._walkers),
            "walkers_pending_attach": len(self._pending_attach),
            "walkers_pending_start": len(self._pending_start),
            "event_actors": len(self._event_actors),
            "stop3_cleared": stop3_cleared,
            "is_night": bool(self._weather.get("is_night")),
            "lights_on": bool(self._weather.get("lights_on")),
        }

    def cleanup(self, client=None, world=None, carla=None, close_server: bool = True):
        """Stop all walker AI controllers, unfreeze traffic lights, destroy every tracked actor, and stop HTTP server."""
        client = client or self._last_client
        carla = carla or self._last_carla
        self._unfreeze_tls(expired_only=False)
        self._pending_attach.clear()
        self._pending_start.clear()
        self._pending_lights.clear()
        self._spawn_tick.clear()
        self._active_events.clear()

        for ctrl in self._controllers:
            try:
                ctrl.stop()
            except Exception:
                pass
        all_actors = list(self._controllers) + list(self._walkers) + list(self._vehicles) + list(self._event_actors)
        self._controllers.clear()
        self._walkers.clear()
        self._vehicles.clear()
        self._event_actors.clear()
        self._walker_to_ctrl.clear()
        self._vehicles_target = 0
        self._walkers_target = 0
        self._destroy_actors(all_actors, client=client, carla=carla)
        self._refresh_status_snapshot()
        if close_server:
            self.close()
