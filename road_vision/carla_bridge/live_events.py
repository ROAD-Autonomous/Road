"""Safe, declarative JSON-DSL live event & scenario registry/executor for CARLA (carla_bridge only).

Security & Architecture Invariants:
- ZERO `eval()`, `exec()`, `compile()`, or dynamic code execution.
- ZERO `world.tick()` calls — strictly stepped inside the caller's synchronous tick loop.
- Strict schema & range whitelist validation for every action, location, trigger, and blueprint.
- Multi-actor lifecycle tracking guarantees zero stray actors on finish, cancel, reset, or cleanup.
"""

from __future__ import annotations

import copy
import math
import re
import time


MIN_EVENT_AHEAD_M = 18.0
MAX_EVENT_ROUTE_SNAP_M = 15.0

ALLOWED_EVENT_ACTIONS = (
    "weather_change",
    "ped_cross",
    "ped_group_cross",
    "veh_slow_lead",
    "veh_hard_brake",
    "veh_cutin",
    "veh_parked_obstacle",
    "veh_cross_traffic",
    "tl_override",
)
ALLOWED_LOCATION_MODES = ("ego_ahead", "route_s", "world_xy")
ALLOWED_TRIGGER_TYPES = ("immediate", "distance", "delay")

ALLOWED_VEHICLE_BLUEPRINTS = (
    "vehicle.audi.a2",
    "vehicle.tesla.model3",
    "vehicle.volkswagen.t2",
    "vehicle.nissan.patrol",
    "vehicle.toyota.prius",
    "vehicle.mini.cooper_s",
)

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")

# Machine-readable schema metadata exposed to dashboard UI & API consumers
EVENT_ACTION_SPECS: dict[str, dict] = {
    "ped_cross": {
        "label": "전방 무단횡단 보행자",
        "category": "pedestrian",
        "hazards": ["ped"],
        "defaults": {"direction": "right_to_left", "speed_mps": 1.5},
        "fields": [
            {"name": "direction", "type": "enum", "values": ["right_to_left", "left_to_right"]},
            {"name": "speed_mps", "type": "float", "min": 0.4, "max": 3.5},
        ],
    },
    "ped_group_cross": {
        "label": "횡단보도 보행자 무리 (2~4명)",
        "category": "pedestrian",
        "hazards": ["ped"],
        "defaults": {"count": 3, "direction": "right_to_left", "speed_mps": 1.4, "spacing_m": 1.4},
        "fields": [
            {"name": "count", "type": "int", "min": 2, "max": 4},
            {"name": "direction", "type": "enum", "values": ["right_to_left", "left_to_right"]},
            {"name": "speed_mps", "type": "float", "min": 0.4, "max": 3.5},
            {"name": "spacing_m", "type": "float", "min": 0.8, "max": 3.0},
        ],
    },
    "veh_slow_lead": {
        "label": "저속 선행 차량",
        "category": "vehicle",
        "hazards": ["lead"],
        "defaults": {"speed_mps": 3.0, "duration_s": 12.0, "blueprint": "vehicle.audi.a2"},
        "fields": [
            {"name": "speed_mps", "type": "float", "min": 0.0, "max": 12.0},
            {"name": "duration_s", "type": "float", "min": 2.0, "max": 25.0},
            {"name": "blueprint", "type": "enum", "values": list(ALLOWED_VEHICLE_BLUEPRINTS)},
        ],
    },
    "veh_hard_brake": {
        "label": "전방 선행차 급제동",
        "category": "vehicle",
        "hazards": ["lead"],
        "defaults": {"speed_mps": 6.0, "decel_mps2": 5.5, "hold_s": 2.5, "blueprint": "vehicle.tesla.model3"},
        "fields": [
            {"name": "speed_mps", "type": "float", "min": 1.0, "max": 12.0},
            {"name": "decel_mps2", "type": "float", "min": 1.5, "max": 8.0},
            {"name": "hold_s", "type": "float", "min": 0.5, "max": 10.0},
            {"name": "blueprint", "type": "enum", "values": list(ALLOWED_VEHICLE_BLUEPRINTS)},
        ],
    },
    "veh_cutin": {
        "label": "인접 차로 끼어들기 (Cut-in)",
        "category": "vehicle",
        "hazards": ["lead"],
        "defaults": {
            "speed_mps": 5.0,
            "from_d_m": 3.4,
            "to_d_m": 0.0,
            "lc_duration_s": 2.2,
            "duration_s": 10.0,
            "blueprint": "vehicle.tesla.model3",
        },
        "fields": [
            {"name": "speed_mps", "type": "float", "min": 2.0, "max": 12.0},
            {"name": "from_d_m", "type": "float", "min": -5.0, "max": 5.0},
            {"name": "to_d_m", "type": "float", "min": -2.0, "max": 2.0},
            {"name": "lc_duration_s", "type": "float", "min": 1.2, "max": 4.5},
            {"name": "duration_s", "type": "float", "min": 4.0, "max": 20.0},
            {"name": "blueprint", "type": "enum", "values": list(ALLOWED_VEHICLE_BLUEPRINTS)},
        ],
    },
    "veh_parked_obstacle": {
        "label": "갓길 주정차 + 은폐 보행자",
        "category": "occlusion",
        "hazards": ["lead", "occ", "ped"],
        "defaults": {
            "duration_s": 14.0,
            "ped_emerge": True,
            "ped_speed_mps": 1.5,
            "ped_offset_m": 4.5,
            "blueprint": "vehicle.volkswagen.t2",
        },
        "fields": [
            {"name": "duration_s", "type": "float", "min": 3.0, "max": 25.0},
            {"name": "ped_emerge", "type": "bool"},
            {"name": "ped_speed_mps", "type": "float", "min": 0.5, "max": 3.0},
            {"name": "ped_offset_m", "type": "float", "min": 2.0, "max": 8.0},
            {"name": "blueprint", "type": "enum", "values": list(ALLOWED_VEHICLE_BLUEPRINTS)},
        ],
    },
    "veh_cross_traffic": {
        "label": "교차로 좌측 접근 차량 (RTOR 시연)",
        "category": "traffic_law",
        "hazards": ["lead"],
        "defaults": {
            "direction": "left_to_right",
            "speed_mps": 6.0,
            "start_d_m": 10.0,
            "end_d_m": -10.0,
            "blueprint": "vehicle.audi.a2",
        },
        "fields": [
            {"name": "direction", "type": "enum", "values": ["left_to_right", "right_to_left"]},
            {"name": "speed_mps", "type": "float", "min": 2.0, "max": 12.0},
            {"name": "start_d_m", "type": "float", "min": 4.0, "max": 18.0},
            {"name": "end_d_m", "type": "float", "min": -18.0, "max": 18.0},
            {"name": "blueprint", "type": "enum", "values": list(ALLOWED_VEHICLE_BLUEPRINTS)},
        ],
    },
    "tl_override": {
        "label": "전방 신호등 강제 제어",
        "category": "traffic_law",
        "hazards": [],
        "defaults": {"tl_state": "red", "tl_duration_s": 8.0},
        "fields": [
            {"name": "tl_state", "type": "enum", "values": ["red", "yellow", "green"]},
            {"name": "tl_duration_s", "type": "float", "min": 1.0, "max": 20.0},
        ],
    },
    "weather_change": {
        "label": "실시간 날씨·주야간 전환",
        "category": "environment",
        "hazards": [],
        "defaults": {"weather_preset": "HardRainNoon", "low_reflection_rain": False, "auto_night_lights": True},
        "fields": [
            {"name": "weather_preset", "type": "string"},
            {"name": "low_reflection_rain", "type": "bool"},
            {"name": "auto_night_lights", "type": "bool"},
        ],
    },
}


BUILTIN_SCENARIO_CATALOG: list[dict] = [
    {
        "id": "builtin_ped_cross",
        "title": "전방 무단횡단 (S1)",
        "category": "pedestrian",
        "description": "자차 전방 28m 우측 인도에서 보행자 1명이 도로를 횡단합니다.",
        "builtin": True,
        "events": [
            {
                "id": "ped_cross_1",
                "title": "전방 무단횡단",
                "location": {"mode": "ego_ahead", "offset_m": 28.0, "d_m": -3.5},
                "trigger": {"type": "immediate"},
                "action": {"type": "ped_cross", "params": {"direction": "right_to_left", "speed_mps": 1.5}},
            }
        ],
    },
    {
        "id": "builtin_ped_group",
        "title": "횡단보도 보행자 무리 (3명)",
        "category": "pedestrian",
        "description": "자차 전방 30m에서 보행자 3명이 간격을 두고 동시 횡단합니다.",
        "builtin": True,
        "events": [
            {
                "id": "ped_group_1",
                "title": "횡단보도 보행자 무리",
                "location": {"mode": "ego_ahead", "offset_m": 30.0, "d_m": -3.5},
                "trigger": {"type": "immediate"},
                "action": {
                    "type": "ped_group_cross",
                    "params": {"count": 3, "direction": "right_to_left", "speed_mps": 1.4, "spacing_m": 1.4},
                },
            }
        ],
    },
    {
        "id": "builtin_veh_slow",
        "title": "저속 선행차 추종 (S7)",
        "category": "vehicle",
        "description": "전방 30m에 3.0m/s 저속 차량이 12초간 주행합니다.",
        "builtin": True,
        "events": [
            {
                "id": "veh_slow_1",
                "title": "저속 선행차",
                "location": {"mode": "ego_ahead", "offset_m": 30.0, "d_m": 0.0},
                "trigger": {"type": "immediate"},
                "action": {"type": "veh_slow_lead", "params": {"speed_mps": 3.0, "duration_s": 12.0}},
            }
        ],
    },
    {
        "id": "builtin_veh_brake",
        "title": "전방 선행차 급제동 (S8)",
        "category": "vehicle",
        "description": "전방 32m 선행차가 1초 주행 후 -5.5m/s² 급제동합니다.",
        "builtin": True,
        "events": [
            {
                "id": "veh_brake_1",
                "title": "전방 급제동",
                "location": {"mode": "ego_ahead", "offset_m": 32.0, "d_m": 0.0},
                "trigger": {"type": "immediate"},
                "action": {
                    "type": "veh_hard_brake",
                    "params": {"speed_mps": 6.0, "decel_mps2": 5.5, "hold_s": 2.5},
                },
            }
        ],
    },
    {
        "id": "builtin_veh_cutin",
        "title": "좌측 차로 끼어들기 (S9)",
        "category": "vehicle",
        "description": "좌측 인접 차로(d=+3.4m) 차량이 자차 차선으로 S-커브 끼어들기를 수행합니다.",
        "builtin": True,
        "events": [
            {
                "id": "veh_cutin_1",
                "title": "좌측 끼어들기",
                "location": {"mode": "ego_ahead", "offset_m": 26.0, "d_m": 3.4},
                "trigger": {"type": "immediate"},
                "action": {
                    "type": "veh_cutin",
                    "params": {"speed_mps": 5.0, "from_d_m": 3.4, "to_d_m": 0.0, "lc_duration_s": 2.2, "duration_s": 10.0},
                },
            }
        ],
    },
    {
        "id": "builtin_occ_ped",
        "title": "주정차 차량 뒤 은폐 보행자 (S3)",
        "category": "occlusion",
        "description": "우측 갓길 밴 뒤에서 보행자가 갑자기 튀어나오는 은폐 시나리오입니다.",
        "builtin": True,
        "events": [
            {
                "id": "occ_ped_1",
                "title": "은폐 보행자 출현",
                "location": {"mode": "ego_ahead", "offset_m": 30.0, "d_m": -2.4},
                "trigger": {"type": "immediate"},
                "action": {
                    "type": "veh_parked_obstacle",
                    "params": {"duration_s": 14.0, "ped_emerge": True, "ped_speed_mps": 1.5, "ped_offset_m": 4.5},
                },
            }
        ],
    },
    {
        "id": "builtin_rtor_cross",
        "title": "좌측 교차차량 접근 (RTOR 검증)",
        "category": "traffic_law",
        "description": "전방 교차로 좌측에서 교차 차량이 가로질러 지나갑니다.",
        "builtin": True,
        "events": [
            {
                "id": "rtor_cross_1",
                "title": "좌측 교차차량",
                "location": {"mode": "ego_ahead", "offset_m": 24.0, "d_m": 10.0},
                "trigger": {"type": "immediate"},
                "action": {
                    "type": "veh_cross_traffic",
                    "params": {"direction": "left_to_right", "speed_mps": 6.0, "start_d_m": 10.0, "end_d_m": -10.0},
                },
            }
        ],
    },
    {
        "id": "builtin_tl_red",
        "title": "전방 신호등 적색 8초 고정",
        "category": "traffic_law",
        "description": "가장 가까운 차량 신호등을 8초간 적색으로 고정 후 자동 해제합니다.",
        "builtin": True,
        "events": [
            {
                "id": "tl_red_1",
                "title": "신호등 빨간불 8초",
                "location": {"mode": "ego_ahead", "offset_m": 25.0, "d_m": 0.0},
                "trigger": {"type": "immediate"},
                "action": {"type": "tl_override", "params": {"tl_state": "red", "tl_duration_s": 8.0}},
            }
        ],
    },
    {
        "id": "builtin_rain_night",
        "title": "야간 폭우 + 가로등·헤드라이트 자동 점등",
        "category": "environment",
        "description": "즉시 HardRainNight으로 전환하고 가로등 및 차량 전조등을 점등합니다.",
        "builtin": True,
        "events": [
            {
                "id": "rain_night_1",
                "title": "야간 폭우 전환",
                "location": {"mode": "ego_ahead", "offset_m": 20.0, "d_m": 0.0},
                "trigger": {"type": "immediate"},
                "action": {
                    "type": "weather_change",
                    "params": {"weather_preset": "HardRainNight", "low_reflection_rain": True, "auto_night_lights": True},
                },
            }
        ],
    },
    {
        "id": "builtin_combo_storm_ped",
        "title": "[복합] 야간 우천 + 2초 뒤 무단횡단",
        "category": "composite",
        "description": "MidRainyNight로 즉시 전환한 뒤 2초 후 전방 30m에 보행자 무단횡단을 주입합니다.",
        "builtin": True,
        "events": [
            {
                "id": "combo_weather",
                "title": "야간 우천 전환",
                "location": {"mode": "ego_ahead", "offset_m": 20.0, "d_m": 0.0},
                "trigger": {"type": "immediate"},
                "action": {
                    "type": "weather_change",
                    "params": {"weather_preset": "MidRainyNight", "low_reflection_rain": False, "auto_night_lights": True},
                },
            },
            {
                "id": "combo_ped",
                "title": "야간 우천 무단횡단",
                "location": {"mode": "ego_ahead", "offset_m": 30.0, "d_m": -3.5},
                "trigger": {"type": "delay", "delay_s": 2.0},
                "action": {"type": "ped_cross", "params": {"direction": "right_to_left", "speed_mps": 1.5}},
            },
        ],
    },
]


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


def _validate_blueprint(bp_val, default_bp: str) -> str:
    if bp_val is None or bp_val == "":
        return default_bp
    if not isinstance(bp_val, str) or bp_val not in ALLOWED_VEHICLE_BLUEPRINTS:
        raise ValueError(f"unsupported vehicle blueprint {bp_val!r}; allowed: {list(ALLOWED_VEHICLE_BLUEPRINTS)}")
    return bp_val


def validate_event_payload(payload: dict, weather_validator=None, weather_defaults: dict | None = None) -> dict:
    """Strict whitelist validation for lightweight JSON-DSL event injection (ZERO eval/exec)."""
    if not isinstance(payload, dict):
        raise ValueError("event payload must be a JSON object")

    action = payload.get("action")
    if not isinstance(action, dict):
        raise ValueError("action object is required")
    atype = action.get("type")
    if atype not in ALLOWED_EVENT_ACTIONS:
        raise ValueError(f"unsupported action.type {atype!r}; allowed: {list(ALLOWED_EVENT_ACTIONS)}")
    params = action.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("action.params must be an object")

    # Determine direction-aware default d_m before validating location
    default_d = 0.0
    if atype in ("ped_cross", "ped_group_cross"):
        direction_hint = params.get("direction", "right_to_left")
        default_d = 3.5 if direction_hint == "left_to_right" else -3.5
    elif atype == "veh_cutin":
        default_d = float(params.get("from_d_m", 3.4)) if isinstance(params.get("from_d_m"), (int, float)) else 3.4
    elif atype == "veh_parked_obstacle":
        default_d = -2.4
    elif atype == "veh_cross_traffic":
        direction_hint = params.get("direction", "left_to_right")
        default_d = 10.0 if direction_hint == "left_to_right" else -10.0

    loc = payload.get("location") or {"mode": "ego_ahead", "offset_m": 28.0, "d_m": default_d}
    if not isinstance(loc, dict):
        raise ValueError("location must be an object")
    lmode = loc.get("mode", "ego_ahead")
    if lmode not in ALLOWED_LOCATION_MODES:
        raise ValueError(f"unsupported location.mode {lmode!r}; allowed: {list(ALLOWED_LOCATION_MODES)}")

    clean_loc: dict[str, object] = {"mode": lmode}
    if lmode == "ego_ahead":
        raw_off = loc.get("offset_m", 28.0)
        clean_loc["offset_m"] = max(MIN_EVENT_AHEAD_M, _finite_float(raw_off, "location.offset_m", 0.0, 120.0))
    elif lmode == "route_s":
        clean_loc["s_m"] = _finite_float(loc.get("s_m"), "location.s_m", 0.0, 10000.0)
    elif lmode == "world_xy":
        clean_loc["x"] = _finite_float(loc.get("x"), "location.x", -1000.0, 1000.0)
        clean_loc["y"] = _finite_float(loc.get("y"), "location.y", -1000.0, 1000.0)
    d_lim = 20.0 if atype == "veh_cross_traffic" else 10.0
    raw_d = loc.get("d_m", default_d)
    clean_loc["d_m"] = _finite_float(raw_d, "location.d_m", -d_lim, d_lim)

    trig = payload.get("trigger") or {"type": "immediate"}
    if not isinstance(trig, dict):
        raise ValueError("trigger must be an object")
    ttype = trig.get("type", "immediate")
    if ttype not in ALLOWED_TRIGGER_TYPES:
        raise ValueError(f"unsupported trigger.type {ttype!r}; allowed: {list(ALLOWED_TRIGGER_TYPES)}")
    clean_trig: dict[str, object] = {"type": ttype}
    if ttype == "distance":
        clean_trig["distance_m"] = _finite_float(trig.get("distance_m", 25.0), "trigger.distance_m", 5.0, 100.0)
    elif ttype == "delay":
        clean_trig["delay_s"] = _finite_float(trig.get("delay_s", 1.0), "trigger.delay_s", 0.0, 30.0)

    clean_params: dict[str, object] = {}
    if atype == "weather_change":
        w_in = dict(params)
        if "weather_preset" in w_in and "preset" not in w_in:
            w_in["preset"] = w_in.pop("weather_preset")
        if "preset" not in w_in and not any(
            k in w_in for k in ("rain", "precipitation", "wetness", "puddles", "precipitation_deposits", "fog", "fog_density", "sun_altitude", "sun_altitude_angle")
        ):
            w_in["preset"] = "HardRainNoon"
        w_in.setdefault("low_reflection_rain", False)
        w_in.setdefault("auto_night_lights", True)
        if weather_validator is not None:
            clean_params = weather_validator(w_in, weather_defaults or {})
        else:
            clean_params = w_in
    elif atype == "ped_cross":
        direction = params.get("direction", "right_to_left")
        if direction not in ("right_to_left", "left_to_right"):
            raise ValueError("direction must be 'right_to_left' or 'left_to_right'")
        clean_params = {
            "direction": direction,
            "speed_mps": _finite_float(params.get("speed_mps", 1.5), "speed_mps", 0.4, 3.5),
        }
    elif atype == "ped_group_cross":
        direction = params.get("direction", "right_to_left")
        if direction not in ("right_to_left", "left_to_right"):
            raise ValueError("direction must be 'right_to_left' or 'left_to_right'")
        clean_params = {
            "count": _int_range(params.get("count", 3), "count", 2, 4),
            "direction": direction,
            "speed_mps": _finite_float(params.get("speed_mps", 1.4), "speed_mps", 0.4, 3.5),
            "spacing_m": _finite_float(params.get("spacing_m", 1.4), "spacing_m", 0.8, 3.0),
        }
    elif atype == "veh_slow_lead":
        clean_params = {
            "speed_mps": _finite_float(params.get("speed_mps", 3.0), "speed_mps", 0.0, 12.0),
            "duration_s": _finite_float(params.get("duration_s", 12.0), "duration_s", 2.0, 25.0),
            "blueprint": _validate_blueprint(params.get("blueprint"), "vehicle.audi.a2"),
        }
    elif atype == "veh_hard_brake":
        clean_params = {
            "speed_mps": _finite_float(params.get("speed_mps", 6.0), "speed_mps", 1.0, 12.0),
            "decel_mps2": _finite_float(params.get("decel_mps2", 5.5), "decel_mps2", 1.5, 8.0),
            "hold_s": _finite_float(params.get("hold_s", 2.5), "hold_s", 0.5, 10.0),
            "blueprint": _validate_blueprint(params.get("blueprint"), "vehicle.tesla.model3"),
        }
    elif atype == "veh_cutin":
        from_d = _finite_float(params.get("from_d_m", clean_loc["d_m"]), "from_d_m", -5.0, 5.0)
        to_d = _finite_float(params.get("to_d_m", 0.0), "to_d_m", -2.0, 2.0)
        if abs(from_d - to_d) < 1.0:
            raise ValueError("veh_cutin requires |from_d_m - to_d_m| >= 1.0m")
        clean_loc["d_m"] = from_d
        clean_params = {
            "speed_mps": _finite_float(params.get("speed_mps", 5.0), "speed_mps", 2.0, 12.0),
            "from_d_m": from_d,
            "to_d_m": to_d,
            "lc_duration_s": _finite_float(params.get("lc_duration_s", 2.2), "lc_duration_s", 1.2, 4.5),
            "duration_s": _finite_float(params.get("duration_s", 10.0), "duration_s", 4.0, 20.0),
            "blueprint": _validate_blueprint(params.get("blueprint"), "vehicle.tesla.model3"),
        }
    elif atype == "veh_parked_obstacle":
        ped_emerge = params.get("ped_emerge", True)
        if not isinstance(ped_emerge, bool):
            raise ValueError("ped_emerge must be a boolean")
        clean_params = {
            "duration_s": _finite_float(params.get("duration_s", 14.0), "duration_s", 3.0, 25.0),
            "ped_emerge": ped_emerge,
            "ped_speed_mps": _finite_float(params.get("ped_speed_mps", 1.5), "ped_speed_mps", 0.5, 3.0),
            "ped_offset_m": _finite_float(params.get("ped_offset_m", 4.5), "ped_offset_m", 2.0, 8.0),
            "blueprint": _validate_blueprint(params.get("blueprint"), "vehicle.volkswagen.t2"),
        }
    elif atype == "veh_cross_traffic":
        direction = params.get("direction", "left_to_right")
        if direction not in ("left_to_right", "right_to_left"):
            raise ValueError("direction must be 'left_to_right' or 'right_to_left'")
        start_d_mag = _finite_float(abs(params.get("start_d_m", 10.0)), "start_d_m", 4.0, 18.0)
        start_d = start_d_mag if direction == "left_to_right" else -start_d_mag
        default_end = -start_d
        end_d = _finite_float(params.get("end_d_m", default_end), "end_d_m", -18.0, 18.0)
        clean_loc["d_m"] = start_d
        clean_params = {
            "direction": direction,
            "speed_mps": _finite_float(params.get("speed_mps", 6.0), "speed_mps", 2.0, 12.0),
            "start_d_m": start_d,
            "end_d_m": end_d,
            "blueprint": _validate_blueprint(params.get("blueprint"), "vehicle.audi.a2"),
        }
    elif atype == "tl_override":
        tl_state = str(params.get("tl_state", "red")).lower()
        if tl_state not in ("red", "yellow", "green"):
            raise ValueError("tl_state must be 'red', 'yellow', or 'green'")
        clean_params = {
            "tl_state": tl_state,
            "tl_duration_s": _finite_float(params.get("tl_duration_s", 8.0), "tl_duration_s", 1.0, 20.0),
        }

    eid = str(payload.get("id") or f"evt_{int(time.time() * 1000) % 1000000}")[:48]
    title = str(payload.get("title") or atype)[:80]
    return {
        "id": eid,
        "title": title,
        "location": clean_loc,
        "trigger": clean_trig,
        "action": {"type": atype, "params": clean_params},
    }


def validate_scenario_definition(payload: dict, weather_validator=None, weather_defaults: dict | None = None) -> dict:
    """Validate a named single-event or multi-event custom scenario bundle (ZERO eval/exec)."""
    if not isinstance(payload, dict):
        raise ValueError("scenario payload must be a JSON object")

    raw_id = payload.get("id")
    if raw_id is None or str(raw_id).strip() == "":
        raw_id = f"custom_{int(time.time() * 1000) % 1000000}"
    sid = str(raw_id).strip()
    if not _SAFE_ID_RE.match(sid):
        raise ValueError("scenario id must match ^[A-Za-z0-9][A-Za-z0-9_.-]{0,47}$")
    if sid.startswith("builtin_"):
        raise ValueError("custom scenario id cannot start with reserved prefix 'builtin_'")

    title = str(payload.get("title") or sid).strip()[:80]
    if not title:
        raise ValueError("scenario title must be non-empty")
    category = str(payload.get("category") or "custom").strip()[:32]
    description = str(payload.get("description") or "").strip()[:240]

    raw_events = payload.get("events")
    if raw_events is None:
        # Convenience: accept a single event definition directly (action/location/trigger at top level)
        if "action" in payload:
            raw_events = [
                {
                    "id": f"{sid}_1",
                    "title": title,
                    "location": payload.get("location"),
                    "trigger": payload.get("trigger"),
                    "action": payload.get("action"),
                }
            ]
        else:
            raise ValueError("scenario requires either 'events' list or top-level 'action'")

    if not isinstance(raw_events, list) or not (1 <= len(raw_events) <= 8):
        raise ValueError("scenario 'events' must contain between 1 and 8 event objects")

    clean_events = []
    for idx, ev in enumerate(raw_events, start=1):
        if not isinstance(ev, dict):
            raise ValueError(f"events[{idx - 1}] must be an object")
        ev_copy = dict(ev)
        ev_copy.setdefault("id", f"{sid}_{idx}")
        ev_copy.setdefault("title", f"{title} #{idx}" if len(raw_events) > 1 else title)
        clean_events.append(
            validate_event_payload(
                ev_copy,
                weather_validator=weather_validator,
                weather_defaults=weather_defaults,
            )
        )

    return {
        "id": sid,
        "title": title,
        "category": category,
        "description": description,
        "builtin": False,
        "events": clean_events,
    }


def plan_event_execution(spec: dict, route=None, s_now: float = 0.0) -> dict:
    """Dry-run execution planner: resolves coordinates, safety clamps, actor count, and hazards without CARLA."""
    loc = spec["location"]
    atype = spec["action"]["type"]
    params = spec["action"]["params"]
    s_cur = float(s_now)

    clamped = False
    if loc["mode"] == "ego_ahead":
        s_target = s_cur + max(MIN_EVENT_AHEAD_M, float(loc["offset_m"]))
        d_target = float(loc["d_m"])
    elif loc["mode"] == "route_s":
        raw_s = float(loc["s_m"])
        s_target = max(s_cur + MIN_EVENT_AHEAD_M, raw_s)
        clamped = s_target > raw_s + 1e-6
        d_target = float(loc["d_m"])
    elif loc["mode"] == "world_xy":
        if route is None or not hasattr(route, "project"):
            raise ValueError("world_xy event requires active route")
        proj_s, proj_d, _ = route.project(float(loc["x"]), float(loc["y"]))
        if abs(float(proj_d)) > MAX_EVENT_ROUTE_SNAP_M:
            raise ValueError(f"world_xy is {abs(float(proj_d)):.1f}m off route (max {MAX_EVENT_ROUTE_SNAP_M}m)")
        s_target = max(s_cur + MIN_EVENT_AHEAD_M, float(proj_s))
        clamped = s_target > float(proj_s) + 1e-6
        d_target = float(loc["d_m"])
    else:
        s_target = s_cur + 28.0
        d_target = float(loc["d_m"])

    pose = None
    if route is not None and hasattr(route, "pose"):
        try:
            px, py, pyaw = route.pose(s_target, d_target)
            pose = {"x": round(float(px), 2), "y": round(float(py), 2), "yaw_deg": round(float(pyaw), 1)}
        except Exception:
            pose = None

    actor_count = 0
    if atype in ("ped_cross", "veh_slow_lead", "veh_hard_brake", "veh_cutin", "veh_cross_traffic"):
        actor_count = 1
    elif atype == "ped_group_cross":
        actor_count = int(params.get("count", 3))
    elif atype == "veh_parked_obstacle":
        actor_count = 2 if params.get("ped_emerge", True) else 1

    meta = EVENT_ACTION_SPECS.get(atype, {})
    return {
        "id": spec["id"],
        "title": spec["title"],
        "action_type": atype,
        "s_target": round(s_target, 2),
        "d_target": round(d_target, 2),
        "pose": pose,
        "ahead_clamped": clamped,
        "actor_count": actor_count,
        "hazards": list(meta.get("hazards", [])),
        "trigger": dict(spec["trigger"]),
    }


class LiveEventEngine:
    """Manages active JSON-DSL events, traffic-light overrides, and the custom scenario catalog.

    Never calls `world.tick()`. All CARLA operations execute strictly inside `step()` / `enqueue_active()`.
    """

    def __init__(
        self,
        *,
        register_spawn,
        is_alive,
        destroy_actors,
        apply_weather,
        set_vehicle_lights,
        lights_on_fn,
        record_error,
        weather_validator,
        weather_defaults: dict,
    ):
        self._register_spawn = register_spawn
        self._is_alive = is_alive
        self._destroy_actors = destroy_actors
        self._apply_weather = apply_weather
        self._set_vehicle_lights = set_vehicle_lights
        self._lights_on_fn = lights_on_fn
        self._record_error = record_error
        self._weather_validator = weather_validator
        self._weather_defaults = dict(weather_defaults)

        self.active_events: list[dict] = []
        self.recent_events: list[dict] = []
        self.event_actors: list = []
        self.overridden_tls: dict[int, dict] = {}
        self.custom_scenarios: dict[str, dict] = {}

    # ------------------------------------------------------------------ Catalog API (thread-safe via caller lock)
    def list_catalog(self) -> dict:
        return {
            "builtin": copy.deepcopy(BUILTIN_SCENARIO_CATALOG),
            "custom": copy.deepcopy(list(self.custom_scenarios.values())),
            "action_specs": copy.deepcopy(EVENT_ACTION_SPECS),
            "supported_actions": list(ALLOWED_EVENT_ACTIONS),
            "supported_locations": list(ALLOWED_LOCATION_MODES),
            "supported_triggers": list(ALLOWED_TRIGGER_TYPES),
            "allowed_blueprints": list(ALLOWED_VEHICLE_BLUEPRINTS),
        }

    def register_custom_scenario(self, payload: dict) -> dict:
        spec = validate_scenario_definition(
            payload,
            weather_validator=self._weather_validator,
            weather_defaults=self._weather_defaults,
        )
        self.custom_scenarios[spec["id"]] = copy.deepcopy(spec)
        return copy.deepcopy(spec)

    def resolve_scenario_events(self, scenario_id: str, overrides: dict | None = None) -> tuple[dict, list[dict]]:
        target = None
        for item in BUILTIN_SCENARIO_CATALOG:
            if item["id"] == scenario_id:
                target = item
                break
        if target is None:
            target = self.custom_scenarios.get(scenario_id)
        if target is None:
            raise ValueError(f"unknown scenario id: {scenario_id!r}")

        overrides = overrides or {}
        if not isinstance(overrides, dict):
            raise ValueError("overrides must be a JSON object")

        loc_ov = overrides.get("location")
        trig_ov = overrides.get("trigger")
        params_ov = overrides.get("params")

        resolved: list[dict] = []
        ts_tag = int(time.time() * 1000) % 100000
        for idx, raw_ev in enumerate(target["events"], start=1):
            ev = copy.deepcopy(raw_ev)
            ev["id"] = f"{scenario_id}_{idx}_{ts_tag}"[:48]
            if isinstance(loc_ov, dict):
                ev["location"] = {**(ev.get("location") or {}), **loc_ov}
            if isinstance(trig_ov, dict):
                ev["trigger"] = {**(ev.get("trigger") or {}), **trig_ov}
            if isinstance(params_ov, dict):
                ev["action"] = {
                    "type": ev["action"]["type"],
                    "params": {**(ev["action"].get("params") or {}), **params_ov},
                }
            resolved.append(
                validate_event_payload(
                    ev,
                    weather_validator=self._weather_validator,
                    weather_defaults=self._weather_defaults,
                )
            )
        return copy.deepcopy(target), resolved

    # ------------------------------------------------------------------ Runtime execution (tick thread ONLY)
    def _ground_z(self, world, carla, x: float, y: float) -> float:
        try:
            cmap = world.get_map()
            wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=0.0), project_to_road=True)
            if wp is not None:
                return float(wp.transform.location.z)
        except Exception:
            pass
        return 0.0

    def enqueue_active(self, world, carla, ego, route, s_c, spec: dict) -> dict:
        atype = spec["action"]["type"]
        if atype == "weather_change" and spec["trigger"]["type"] == "immediate":
            self._apply_weather(world, carla, ego, spec["action"]["params"])
            self._append_recent({"id": spec["id"], "title": spec["title"], "type": atype, "status": "DONE"})
            return {"command": "event", "id": spec["id"], "type": atype, "status": "DONE"}

        plan = plan_event_execution(spec, route=route, s_now=float(s_c) if s_c is not None else 0.0)
        s_target = float(plan["s_target"])
        d_target = float(plan["d_target"])

        self.active_events.append({
            "id": spec["id"],
            "title": spec["title"],
            "action": spec["action"],
            "trigger": spec["trigger"],
            "s_target": s_target,
            "d_target": d_target,
            "state": "ARMED",
            "age_s": 0.0,
            "active_s": 0.0,
            "actor": None,
            "actors": [],
            "actor_states": [],
            "s_cur": s_target,
            "d_cur": d_target,
            "v_cur": 0.0,
            "hold_left": 0.0,
            "ped_started": False,
        })
        return {"command": "event", "id": spec["id"], "type": atype, "s_target": round(s_target, 1)}

    def _append_recent(self, rec: dict):
        self.recent_events.append(rec)
        if len(self.recent_events) > 20:
            del self.recent_events[:-20]

    def finish_event(self, ev: dict, status: str, client=None, carla=None):
        actors = list(ev.get("actors") or [])
        if ev.get("actor") is not None and ev["actor"] not in actors:
            actors.append(ev["actor"])
        if actors:
            for a in actors:
                if a in self.event_actors:
                    self.event_actors.remove(a)
            self._destroy_actors(actors, client=client, carla=carla)
            ev["actors"] = []
            ev["actor"] = None
            ev["actor_states"] = []
        ev["state"] = status
        self._append_recent({"id": ev["id"], "title": ev["title"], "type": ev["action"]["type"], "status": status})

    def cancel_events(self, event_id: str | None = None, client=None, carla=None) -> int:
        cancelled = 0
        keep = []
        for ev in self.active_events:
            if event_id is None or ev["id"] == event_id:
                self.finish_event(ev, "CANCELLED", client=client, carla=carla)
                cancelled += 1
            else:
                keep.append(ev)
        self.active_events[:] = keep
        return cancelled

    def unfreeze_tls(self, expired_only: bool = False, dt: float = 0.0):
        done_ids = []
        for tid, rec in list(self.overridden_tls.items()):
            rec["remaining_s"] -= float(dt)
            if not expired_only or rec["remaining_s"] <= 0.0:
                try:
                    rec["actor"].freeze(False)
                except Exception:
                    pass
                done_ids.append(tid)
        for tid in done_ids:
            self.overridden_tls.pop(tid, None)

    def _spawn_single_walker(self, world, carla, x: float, y: float, ryaw: float, yaw_off: float, bp_idx: int = 0):
        bpl = world.get_blueprint_library()
        bps = bpl.filter("walker.pedestrian.*")
        if not bps:
            return None
        bp = bps[bp_idx % len(bps)]
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "true")
        gz = self._ground_z(world, carla, x, y)
        tf = carla.Transform(carla.Location(x=x, y=y, z=gz + 0.95), carla.Rotation(yaw=ryaw + yaw_off))
        a = world.try_spawn_actor(bp, tf)
        if a is not None:
            self._register_spawn(a)
            try:
                a.set_simulate_physics(False)
            except Exception:
                pass
            self.event_actors.append(a)
        return a

    def _spawn_single_vehicle(self, world, carla, x: float, y: float, ryaw: float, yaw_off: float, bp_pattern: str):
        bpl = world.get_blueprint_library()
        bps = bpl.filter(bp_pattern) or bpl.filter("vehicle.audi.a2") or bpl.filter("vehicle.*")
        if not bps:
            return None
        bp = bps[0]
        gz = self._ground_z(world, carla, x, y)
        tf = carla.Transform(carla.Location(x=x, y=y, z=gz + 0.15), carla.Rotation(yaw=ryaw + yaw_off))
        a = world.try_spawn_actor(bp, tf)
        if a is not None:
            self._register_spawn(a)
            try:
                a.set_simulate_physics(False)
            except Exception:
                pass
            if self._lights_on_fn():
                self._set_vehicle_lights(a, carla, True)
            self.event_actors.append(a)
        return a

    def _spawn_event_actors(self, world, carla, route, ev: dict) -> list:
        atype = ev["action"]["type"]
        params = ev["action"]["params"]
        spawned: list = []
        states: list[dict] = []

        if atype == "ped_cross":
            sign = 1.0 if params.get("direction", "right_to_left") == "right_to_left" else -1.0
            x, y, ryaw = route.pose(ev["s_target"], ev["d_target"])
            a = self._spawn_single_walker(world, carla, x, y, ryaw, -90.0 if sign > 0 else 90.0, bp_idx=0)
            if a is not None:
                spawned.append(a)
                states.append({"kind": "walker", "actor": a, "s": ev["s_target"], "d": ev["d_target"]})

        elif atype == "ped_group_cross":
            count = int(params.get("count", 3))
            spacing = float(params.get("spacing_m", 1.4))
            sign = 1.0 if params.get("direction", "right_to_left") == "right_to_left" else -1.0
            for idx in range(count):
                s_i = ev["s_target"] + (idx - 0.5 * (count - 1)) * spacing
                d_i = ev["d_target"] - sign * (idx * 0.45)
                x, y, ryaw = route.pose(s_i, d_i)
                a = self._spawn_single_walker(world, carla, x, y, ryaw, -90.0 if sign > 0 else 90.0, bp_idx=idx)
                if a is not None:
                    spawned.append(a)
                    states.append({"kind": "walker", "actor": a, "s": s_i, "d": d_i})

        elif atype in ("veh_slow_lead", "veh_hard_brake", "veh_cutin"):
            x, y, ryaw = route.pose(ev["s_target"], ev["d_target"])
            bp_pat = str(params.get("blueprint", "vehicle.audi.a2"))
            a = self._spawn_single_vehicle(world, carla, x, y, ryaw, 0.0, bp_pat)
            if a is not None:
                spawned.append(a)
                states.append({"kind": "vehicle", "actor": a, "s": ev["s_target"], "d": ev["d_target"]})

        elif atype == "veh_parked_obstacle":
            x, y, ryaw = route.pose(ev["s_target"], ev["d_target"])
            bp_pat = str(params.get("blueprint", "vehicle.volkswagen.t2"))
            van = self._spawn_single_vehicle(world, carla, x, y, ryaw, 0.0, bp_pat)
            if van is not None:
                spawned.append(van)
                states.append({"kind": "parked", "actor": van, "s": ev["s_target"], "d": ev["d_target"]})
            if params.get("ped_emerge", True):
                ps = ev["s_target"] + float(params.get("ped_offset_m", 4.5))
                pd = ev["d_target"] - 0.35
                px, py, pryaw = route.pose(ps, pd)
                ped = self._spawn_single_walker(world, carla, px, py, pryaw, -90.0, bp_idx=3)
                if ped is not None:
                    spawned.append(ped)
                    states.append({"kind": "emerge_ped", "actor": ped, "s": ps, "d": pd})

        elif atype == "veh_cross_traffic":
            direction = params.get("direction", "left_to_right")
            yaw_off = 90.0 if direction == "left_to_right" else -90.0
            x, y, ryaw = route.pose(ev["s_target"], ev["d_target"])
            bp_pat = str(params.get("blueprint", "vehicle.audi.a2"))
            a = self._spawn_single_vehicle(world, carla, x, y, ryaw, yaw_off, bp_pat)
            if a is not None:
                spawned.append(a)
                states.append({"kind": "cross_vehicle", "actor": a, "s": ev["s_target"], "d": ev["d_target"]})

        ev["actors"] = spawned
        ev["actor"] = spawned[0] if spawned else None
        ev["actor_states"] = states
        return spawned

    def _trigger_tl_override(self, world, carla, ego, params: dict):
        if ego is None or not hasattr(world, "get_actors"):
            return
        try:
            tls = list(world.get_actors().filter("traffic.traffic_light"))
        except Exception:
            tls = []
        if not tls:
            return
        eloc = ego.get_location()
        nearest = min(tls, key=lambda a: math.hypot(a.get_location().x - eloc.x, a.get_location().y - eloc.y))
        tls_enum = getattr(carla, "TrafficLightState", None)
        state_map = {
            "red": getattr(tls_enum, "Red", 0),
            "yellow": getattr(tls_enum, "Yellow", 1),
            "green": getattr(tls_enum, "Green", 2),
        }
        try:
            nearest.set_state(state_map[params["tl_state"]])
            if hasattr(nearest, "freeze"):
                nearest.freeze(True)
            self.overridden_tls[getattr(nearest, "id", id(nearest))] = {
                "actor": nearest,
                "remaining_s": float(params.get("tl_duration_s", 8.0)),
            }
        except Exception as e:
            self._record_error(f"tl_override: {type(e).__name__}: {e}")

    def step(self, world, carla, ego, route, s_c, dt: float, client=None):
        self.unfreeze_tls(expired_only=True, dt=dt)
        if not self.active_events:
            return
        s_now = float(s_c) if s_c is not None else 0.0
        keep = []
        for ev in self.active_events:
            ev["age_s"] += float(dt)
            atype = ev["action"]["type"]
            params = ev["action"]["params"]
            trig = ev["trigger"]

            if ev["state"] == "ARMED":
                fire = False
                if trig["type"] == "immediate":
                    fire = True
                elif trig["type"] == "delay" and ev["age_s"] >= float(trig.get("delay_s", 0.0)):
                    fire = True
                elif trig["type"] == "distance" and (ev["s_target"] - s_now) <= float(trig.get("distance_m", 25.0)):
                    fire = True
                if fire:
                    if atype == "weather_change":
                        self._apply_weather(world, carla, ego, params)
                        self.finish_event(ev, "DONE", client=client, carla=carla)
                        continue
                    elif atype == "tl_override":
                        self._trigger_tl_override(world, carla, ego, params)
                        self.finish_event(ev, "DONE", client=client, carla=carla)
                        continue
                    elif route is not None:
                        spawned = self._spawn_event_actors(world, carla, route, ev)
                        if not spawned:
                            self.finish_event(ev, "SPAWN_FAILED", client=client, carla=carla)
                            continue
                        ev["state"] = "ACTIVE"
                        ev["v_cur"] = float(params.get("speed_mps", 3.0))
                        ev["hold_left"] = float(params.get("hold_s", 2.5))
                if ev["age_s"] > 30.0 and ev["state"] == "ARMED":
                    self.finish_event(ev, "TIMEOUT", client=client, carla=carla)
                    continue
                keep.append(ev)
                continue

            # ACTIVE event stepping
            ev["active_s"] += float(dt)
            actors = [a for a in (ev.get("actors") or []) if self._is_alive(a)]
            if not actors or route is None:
                self.finish_event(ev, "DONE", client=client, carla=carla)
                continue

            if atype == "ped_cross":
                actor = ev["actor"]
                sign = 1.0 if params.get("direction", "right_to_left") == "right_to_left" else -1.0
                ev["d_cur"] += sign * float(params.get("speed_mps", 1.5)) * float(dt)
                x, y, ryaw = route.pose(ev["s_cur"], ev["d_cur"])
                gz = self._ground_z(world, carla, x, y)
                actor.set_transform(carla.Transform(
                    carla.Location(x=x, y=y, z=gz + 0.95),
                    carla.Rotation(yaw=ryaw + (-90.0 if sign > 0 else 90.0)),
                ))
                if abs(ev["d_cur"]) > 6.5 or ev["active_s"] > 20.0 or (s_now - ev["s_cur"]) > 25.0:
                    self.finish_event(ev, "DONE", client=client, carla=carla)
                    continue

            elif atype == "ped_group_cross":
                sign = 1.0 if params.get("direction", "right_to_left") == "right_to_left" else -1.0
                spd = float(params.get("speed_mps", 1.4))
                all_cleared = True
                for st in ev["actor_states"]:
                    a = st["actor"]
                    if not self._is_alive(a):
                        continue
                    st["d"] += sign * spd * float(dt)
                    x, y, ryaw = route.pose(st["s"], st["d"])
                    gz = self._ground_z(world, carla, x, y)
                    a.set_transform(carla.Transform(
                        carla.Location(x=x, y=y, z=gz + 0.95),
                        carla.Rotation(yaw=ryaw + (-90.0 if sign > 0 else 90.0)),
                    ))
                    if abs(st["d"]) <= 6.5:
                        all_cleared = False
                if all_cleared or ev["active_s"] > 22.0 or (s_now - ev["s_cur"]) > 25.0:
                    self.finish_event(ev, "DONE", client=client, carla=carla)
                    continue

            elif atype == "veh_slow_lead":
                actor = ev["actor"]
                ev["s_cur"] += float(params.get("speed_mps", 3.0)) * float(dt)
                x, y, ryaw = route.pose(ev["s_cur"], ev["d_cur"])
                gz = self._ground_z(world, carla, x, y)
                actor.set_transform(carla.Transform(
                    carla.Location(x=x, y=y, z=gz + 0.15),
                    carla.Rotation(yaw=ryaw),
                ))
                if ev["active_s"] > float(params.get("duration_s", 12.0)) or (s_now - ev["s_cur"]) > 25.0:
                    self.finish_event(ev, "DONE", client=client, carla=carla)
                    continue

            elif atype == "veh_hard_brake":
                actor = ev["actor"]
                if ev["active_s"] > 1.0:
                    ev["v_cur"] = max(0.0, ev["v_cur"] - float(params.get("decel_mps2", 5.5)) * float(dt))
                    if ev["v_cur"] <= 0.05:
                        ev["hold_left"] -= float(dt)
                ev["s_cur"] += ev["v_cur"] * float(dt)
                x, y, ryaw = route.pose(ev["s_cur"], ev["d_cur"])
                gz = self._ground_z(world, carla, x, y)
                actor.set_transform(carla.Transform(
                    carla.Location(x=x, y=y, z=gz + 0.15),
                    carla.Rotation(yaw=ryaw),
                ))
                if ev["hold_left"] <= 0.0 or ev["active_s"] > 25.0 or (s_now - ev["s_cur"]) > 25.0:
                    self.finish_event(ev, "DONE", client=client, carla=carla)
                    continue

            elif atype == "veh_cutin":
                actor = ev["actor"]
                from_d = float(params.get("from_d_m", 3.4))
                to_d = float(params.get("to_d_m", 0.0))
                lc_dur = max(0.5, float(params.get("lc_duration_s", 2.2)))
                ev["s_cur"] += float(params.get("speed_mps", 5.0)) * float(dt)
                yaw_off = 0.0
                if ev["active_s"] >= 0.6:
                    frac = min(1.0, (ev["active_s"] - 0.6) / lc_dur)
                    ev["d_cur"] = to_d + (from_d - to_d) * 0.5 * (1.0 + math.cos(math.pi * frac))
                    yaw_sign = 1.0 if from_d > to_d else -1.0
                    yaw_off = yaw_sign * 11.0 * math.sin(math.pi * frac)
                x, y, ryaw = route.pose(ev["s_cur"], ev["d_cur"])
                gz = self._ground_z(world, carla, x, y)
                actor.set_transform(carla.Transform(
                    carla.Location(x=x, y=y, z=gz + 0.15),
                    carla.Rotation(yaw=ryaw + yaw_off),
                ))
                if ev["active_s"] > float(params.get("duration_s", 10.0)) or (s_now - ev["s_cur"]) > 25.0:
                    self.finish_event(ev, "DONE", client=client, carla=carla)
                    continue

            elif atype == "veh_parked_obstacle":
                ped_st = next((st for st in ev["actor_states"] if st["kind"] == "emerge_ped"), None)
                if ped_st is not None and self._is_alive(ped_st["actor"]):
                    rem = ped_st["s"] - s_now
                    if (not ev["ped_started"]) and (rem <= 22.0 or ev["active_s"] >= 1.5):
                        ev["ped_started"] = True
                    if ev["ped_started"] and ped_st["d"] < 6.5:
                        ped_st["d"] += float(params.get("ped_speed_mps", 1.5)) * float(dt)
                        px, py, pryaw = route.pose(ped_st["s"], ped_st["d"])
                        gz = self._ground_z(world, carla, px, py)
                        ped_st["actor"].set_transform(carla.Transform(
                            carla.Location(x=px, y=py, z=gz + 0.95),
                            carla.Rotation(yaw=pryaw - 90.0),
                        ))
                if ev["active_s"] > float(params.get("duration_s", 14.0)) or (s_now - ev["s_cur"]) > 28.0:
                    self.finish_event(ev, "DONE", client=client, carla=carla)
                    continue

            elif atype == "veh_cross_traffic":
                actor = ev["actor"]
                direction = params.get("direction", "left_to_right")
                sign = -1.0 if direction == "left_to_right" else 1.0
                end_d = float(params.get("end_d_m", -10.0 if sign < 0 else 10.0))
                ev["d_cur"] += sign * float(params.get("speed_mps", 6.0)) * float(dt)
                yaw_off = 90.0 if direction == "left_to_right" else -90.0
                x, y, ryaw = route.pose(ev["s_cur"], ev["d_cur"])
                gz = self._ground_z(world, carla, x, y)
                actor.set_transform(carla.Transform(
                    carla.Location(x=x, y=y, z=gz + 0.15),
                    carla.Rotation(yaw=ryaw + yaw_off),
                ))
                reached = (ev["d_cur"] <= end_d) if sign < 0 else (ev["d_cur"] >= end_d)
                if reached or ev["active_s"] > 18.0 or (s_now - ev["s_cur"]) > 30.0:
                    self.finish_event(ev, "DONE", client=client, carla=carla)
                    continue

            keep.append(ev)
        self.active_events[:] = keep

    def reset_all(self, client=None, carla=None):
        self.unfreeze_tls(expired_only=False)
        for ev in list(self.active_events):
            self.finish_event(ev, "RESET", client=client, carla=carla)
        self.active_events.clear()
        if self.event_actors:
            rem = list(self.event_actors)
            self.event_actors.clear()
            self._destroy_actors(rem, client=client, carla=carla)
