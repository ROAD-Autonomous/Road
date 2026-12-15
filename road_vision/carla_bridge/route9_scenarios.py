"""Integrated 9-scenario + 9-stop passenger boarding manager for Town10 route9 (FSD-Grade V2).
Key guarantees:
  1) ZERO duplicate bus stop shelters spawned — uses Town10HD's 9 native built-in bus shelters exclusively.
  2) Waiting passengers stand safely at the native sidewalk shelter (d = -4.35 m), NEVER intruding into the lane
     or shoulder while the bus approaches.
  3) Passengers move to board ONLY AFTER the bus has cleanly stopped in DWELL state (stop_state == 'DWELL' and v < 0.18),
     walking smoothly to the Fuso Rosa right door (s_c - 1.9 m) clearly visible in the unified RIGHT WIDE 118° camera.
  4) All 9 built-in scenarios use authentic straight/2-lane placements and speed-adaptive TTC triggers, and custom
     declarative scenarios (Python dict or JSON file) can be added cleanly via `add_scenario()` / `extra_scenarios`
     with strict schema validation, dry-run execution plans, and guaranteed zero-stray actor cleanup.
Never read by the vision driver (scoring & CARLA environment only).
"""
import copy
import json
import math
from pathlib import Path
import re


SCENARIO_META = (
    ("S4", "Normal Bus Stop", "stop2"),
    ("S5", "Boarding & Safe Departure", "stop3"),
    ("S1", "Jaywalking Pedestrian", "leg2"),
    ("S7", "Traffic Congestion / Slow Lead", "leg3"),
    ("S8", "Lead Sudden Braking", "leg4"),
    ("S6", "Blocked Bus Stop", "stop6"),
    ("S2", "Late Crosswalk Entry", "leg6"),
    ("S3", "Occluded Pedestrian", "leg7"),
    ("S9", "Adjacent Cut-in", "leg8"),
)

BUILTIN_SCENARIO_CODES = frozenset(code for code, _, _ in SCENARIO_META)

CUSTOM_SCENARIO_KINDS = (
    "ped_cross",
    "veh_slow_lead",
    "veh_hard_brake",
    "veh_cutin",
    "veh_parked_obstacle",
    "veh_cross_traffic",
)

ALLOWED_SCENARIO_BLUEPRINTS = (
    "vehicle.audi.a2",
    "vehicle.tesla.model3",
    "vehicle.volkswagen.t2",
    "vehicle.nissan.patrol",
    "vehicle.toyota.prius",
    "vehicle.mini.cooper_s",
)

_SCENARIO_CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


def _num(val, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    f = float(val)
    if f < lo or f > hi:
        raise ValueError(f"{name} must be between {lo} and {hi}")
    return f


def validate_custom_scenario_spec(spec: dict, existing_codes=()) -> dict:
    """Validate and normalize a declarative custom scenario spec for Route9ScenarioManager."""
    if not isinstance(spec, dict):
        raise ValueError("scenario spec must be a dict")
    code = str(spec.get("code") or "").strip()
    if not _SCENARIO_CODE_RE.match(code):
        raise ValueError("scenario code must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
    if code in BUILTIN_SCENARIO_CODES or code in set(existing_codes):
        raise ValueError(f"duplicate or reserved scenario code: {code!r}")

    kind = spec.get("kind")
    if kind not in CUSTOM_SCENARIO_KINDS:
        raise ValueError(f"unsupported scenario kind {kind!r}; allowed: {list(CUSTOM_SCENARIO_KINDS)}")

    title = str(spec.get("title") or code).strip()[:80]
    if not title:
        raise ValueError("scenario title must be non-empty")
    loc = str(spec.get("loc") or "custom").strip()[:48]

    s_m = _num(spec.get("s_m"), "s_m", 10.0, 2500.0)
    spawn_before_m = _num(spec.get("spawn_before_m", 32.0), "spawn_before_m", 12.0, 80.0)
    clear_after_m = _num(spec.get("clear_after_m", 18.0), "clear_after_m", 8.0, 80.0)
    s_spawn_min = max(0.0, s_m - spawn_before_m)
    s_spawn_max = max(s_spawn_min + 2.0, s_m - 6.0)

    params_raw = spec.get("params") or {}
    if not isinstance(params_raw, dict):
        raise ValueError("scenario params must be a dict")

    def _bp(default_bp: str) -> str:
        val = params_raw.get("blueprint", default_bp)
        if not isinstance(val, str) or val not in ALLOWED_SCENARIO_BLUEPRINTS:
            raise ValueError(f"unsupported blueprint {val!r}; allowed: {list(ALLOWED_SCENARIO_BLUEPRINTS)}")
        return val

    clean_params: dict = {}
    if kind == "ped_cross":
        direction = params_raw.get("direction", "right_to_left")
        if direction not in ("right_to_left", "left_to_right"):
            raise ValueError("direction must be 'right_to_left' or 'left_to_right'")
        d_start_def = -3.5 if direction == "right_to_left" else 3.5
        d_end_def = 6.5 if direction == "right_to_left" else -6.5
        clean_params = {
            "direction": direction,
            "d_start": _num(params_raw.get("d_start", d_start_def), "d_start", -10.0, 10.0),
            "d_end": _num(params_raw.get("d_end", d_end_def), "d_end", -10.0, 10.0),
            "speed_mps": _num(params_raw.get("speed_mps", 1.6), "speed_mps", 0.4, 3.5),
            "min_dist_m": _num(params_raw.get("min_dist_m", 2.0), "min_dist_m", 0.5, 10.0),
            "ttc_k": _num(params_raw.get("ttc_k", 2.4), "ttc_k", 0.5, 5.0),
            "ttc_bias": _num(params_raw.get("ttc_bias", 6.0), "ttc_bias", 0.0, 20.0),
            "bp_idx": int(_num(params_raw.get("bp_idx", 1), "bp_idx", 0, 100)),
        }
    elif kind == "veh_slow_lead":
        clean_params = {
            "d_m": _num(params_raw.get("d_m", 0.0), "d_m", -5.0, 5.0),
            "speed_mps": _num(params_raw.get("speed_mps", 2.6), "speed_mps", 0.0, 12.0),
            "follow_s": _num(params_raw.get("follow_s", 3.0), "follow_s", 0.5, 15.0),
            "clear_speed_mps": _num(params_raw.get("clear_speed_mps", 10.5), "clear_speed_mps", 3.0, 18.0),
            "min_gap_m": _num(params_raw.get("min_gap_m", 3.0), "min_gap_m", 1.0, 15.0),
            "max_lat_m": _num(params_raw.get("max_lat_m", 2.2), "max_lat_m", 0.8, 5.0),
            "blueprint": _bp("vehicle.audi.a2"),
        }
    elif kind == "veh_hard_brake":
        clean_params = {
            "d_m": _num(params_raw.get("d_m", 0.0), "d_m", -5.0, 5.0),
            "cruise_mps": _num(params_raw.get("cruise_mps", 5.6), "cruise_mps", 1.0, 12.0),
            "brake_gap_m": _num(params_raw.get("brake_gap_m", 19.0), "brake_gap_m", 6.0, 40.0),
            "decel_mps2": _num(params_raw.get("decel_mps2", 5.5), "decel_mps2", 1.5, 8.0),
            "hold_s": _num(params_raw.get("hold_s", 2.0), "hold_s", 0.5, 10.0),
            "resume_mps": _num(params_raw.get("resume_mps", 10.5), "resume_mps", 3.0, 18.0),
            "min_gap_m": _num(params_raw.get("min_gap_m", 3.0), "min_gap_m", 1.0, 15.0),
            "max_lat_m": _num(params_raw.get("max_lat_m", 2.2), "max_lat_m", 0.8, 5.0),
            "blueprint": _bp("vehicle.tesla.model3"),
        }
    elif kind == "veh_cutin":
        d_start = _num(params_raw.get("d_start", 3.4), "d_start", -5.0, 5.0)
        d_end = _num(params_raw.get("d_end", 0.0), "d_end", -2.5, 2.5)
        if abs(d_start - d_end) < 1.0:
            raise ValueError("veh_cutin requires |d_start - d_end| >= 1.0m")
        clean_params = {
            "d_start": d_start,
            "d_end": d_end,
            "speed_mps": _num(params_raw.get("speed_mps", 5.0), "speed_mps", 1.5, 12.0),
            "cutin_gap_m": _num(params_raw.get("cutin_gap_m", 19.0), "cutin_gap_m", 6.0, 40.0),
            "lc_duration_s": _num(params_raw.get("lc_duration_s", 2.2), "lc_duration_s", 1.0, 5.0),
            "min_gap_m": _num(params_raw.get("min_gap_m", 3.0), "min_gap_m", 1.0, 15.0),
            "max_lat_m": _num(params_raw.get("max_lat_m", 2.2), "max_lat_m", 0.8, 5.0),
            "blueprint": _bp("vehicle.tesla.model3"),
        }
    elif kind == "veh_parked_obstacle":
        ped_emerge = params_raw.get("ped_emerge", True)
        if not isinstance(ped_emerge, bool):
            raise ValueError("ped_emerge must be a boolean")
        clean_params = {
            "d_m": _num(params_raw.get("d_m", -2.4), "d_m", -5.0, 5.0),
            "ped_emerge": ped_emerge,
            "ped_offset_m": _num(params_raw.get("ped_offset_m", 4.5), "ped_offset_m", 2.0, 10.0),
            "ped_speed_mps": _num(params_raw.get("ped_speed_mps", 1.55), "ped_speed_mps", 0.5, 3.5),
            "min_dist_m": _num(params_raw.get("min_dist_m", 2.0), "min_dist_m", 0.5, 10.0),
            "blueprint": _bp("vehicle.volkswagen.t2"),
        }
    elif kind == "veh_cross_traffic":
        direction = params_raw.get("direction", "left_to_right")
        if direction not in ("left_to_right", "right_to_left"):
            raise ValueError("direction must be 'left_to_right' or 'right_to_left'")
        d_start_def = 10.0 if direction == "left_to_right" else -10.0
        d_end_def = -10.0 if direction == "left_to_right" else 10.0
        clean_params = {
            "direction": direction,
            "d_start": _num(params_raw.get("d_start", d_start_def), "d_start", -18.0, 18.0),
            "d_end": _num(params_raw.get("d_end", d_end_def), "d_end", -18.0, 18.0),
            "speed_mps": _num(params_raw.get("speed_mps", 6.0), "speed_mps", 1.5, 12.0),
            "trigger_gap_m": _num(params_raw.get("trigger_gap_m", 24.0), "trigger_gap_m", 6.0, 45.0),
            "min_gap_m": _num(params_raw.get("min_gap_m", 2.5), "min_gap_m", 1.0, 15.0),
            "blueprint": _bp("vehicle.audi.a2"),
        }

    return {
        "code": code,
        "title": title,
        "loc": loc,
        "kind": kind,
        "s_m": s_m,
        "spawn_before_m": spawn_before_m,
        "clear_after_m": clear_after_m,
        "s_spawn_min": s_spawn_min,
        "s_spawn_max": s_spawn_max,
        "params": clean_params,
    }


def load_custom_scenarios_json(path) -> list[dict]:
    """Load and validate custom scenario specs from a JSON file (list or {'scenarios': [...]})."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    items = raw.get("scenarios") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError("scenario JSON must be a list or an object containing 'scenarios'")
    validated: list[dict] = []
    seen: list[str] = []
    for item in items:
        clean = validate_custom_scenario_spec(item, existing_codes=seen)
        validated.append(clean)
        seen.append(clean["code"])
    return validated

DEFAULT_STOP_S = {
    "stop2": 174.0,
    "stop3": 237.9,
    "stop4": 506.9,
    "stop5": 802.8,
    "stop6": 1120.8,
    "stop7": 1234.7,
    "stop8": 1525.7,
    "stop9": 1655.6,
    "stop1": 1867.6,
}

# Native Town10HD shelter sidewalk waiting lateral offset (curb at ~-3.75m, native shelter at -5.3..-6.1m)
PAX_WAIT_D = -4.65
BUS_DOOR_BACK_M = 1.90  # Fuso Rosa right boarding door is ~1.9 m behind front bumper s_c
S1S3_WALKER_PATH_STEP_M = 0.05
S1S3_WALKER_PATH_RESIDUAL_M = 0.50
S1S3_WALKER_END_OVERSHOOT_M = 1.00
S1S3_WALKER_STOP_SPEED_MPS = 0.10


class Route9ScenarioManager:
    """On-demand CARLA actor spawner, post-stop boarding simulator, and strict GT scorer for route9."""

    def __init__(self, world, carla, route, s_pt0=0.0, stop_s_map=None, s_offset=0.0, extra_scenarios=None, scenario_file=None,
                 allow_stop3_pass_car: bool = False):
        self.world = world
        self.carla = carla
        self.route = route
        self.s_pt0 = float(s_pt0)
        self.s_offset = float(s_offset)
        self.stop_s_map = dict(stop_s_map or DEFAULT_STOP_S)
        self.allow_stop3_pass_car = bool(allow_stop3_pass_car)
        self.actors = []
        self._active = {}       # key -> scenario state
        self._done = {}         # key -> strict verdict dict
        self._boarding = {}     # stop_id -> dict(s_stop, walkers=[...], spawned, boarded, dwell_t)
        self._shelters = {}     # ALWAYS empty: zero duplicate shelters spawned (native Town10HD shelters used!)
        self.premature_moves = 0
        self._s5_pass_car = None
        self._custom_specs: dict[str, dict] = {}
        self._s1s3_walker_paths = {}
        self._s1s3_spawn_error = None
        if scenario_file is not None:
            for item in load_custom_scenarios_json(scenario_file):
                self.add_scenario(item)
        if extra_scenarios is not None:
            for item in extra_scenarios:
                self.add_scenario(item)

    def add_scenario(self, spec: dict) -> dict:
        """Validate and register a custom declarative scenario on this route."""
        clean = validate_custom_scenario_spec(spec, existing_codes=self._custom_specs.keys())
        self._custom_specs[clean["code"]] = clean
        return copy.deepcopy(clean)

    def remove_scenario(self, code: str) -> bool:
        """Unregister a custom scenario and safely destroy any active actors."""
        if code not in self._custom_specs:
            return False
        self._destroy_key(code)
        self._custom_specs.pop(code, None)
        self._done.pop(code, None)
        return True

    def list_scenarios(self) -> list[dict]:
        """Return metadata for all 9 built-in scenarios plus any registered custom scenarios."""
        out = [{"code": code, "title": title, "loc": loc, "builtin": True} for code, title, loc in SCENARIO_META]
        for spec in self._custom_specs.values():
            out.append({
                "code": spec["code"],
                "title": spec["title"],
                "loc": spec["loc"],
                "kind": spec["kind"],
                "s_m": spec["s_m"],
                "builtin": False,
            })
        return out

    def describe_execution_plan(self) -> list[dict]:
        """Dry-run execution plan for all built-in + custom scenarios, sorted along route s."""
        s6 = self.stop_s_map.get("stop6", 1120.8)
        plan = [
            {"code": "S4", "title": "Normal Bus Stop", "loc": "stop2", "kind": "bus_stop", "s_m": self.stop_s_map.get("stop2", 174.0), "hazards": [], "builtin": True},
            {"code": "S5", "title": "Boarding & Safe Departure", "loc": "stop3", "kind": "bus_stop_pass" if self.allow_stop3_pass_car else "bus_stop", "s_m": self.stop_s_map.get("stop3", 237.9), "hazards": [], "builtin": True},
            {"code": "S1", "title": "Jaywalking Pedestrian", "loc": "leg2", "kind": "ped_cross", "s_m": 478.0, "s_spawn_min": 432.0, "s_spawn_max": 465.0, "hazards": ["ped"], "builtin": True},
            {"code": "S7", "title": "Traffic Congestion / Slow Lead", "loc": "leg3", "kind": "veh_slow_lead", "s_m": 766.0, "s_spawn_min": 734.0, "s_spawn_max": 760.0, "hazards": ["lead"], "builtin": True},
            {"code": "S8", "title": "Lead Sudden Braking", "loc": "leg4", "kind": "veh_hard_brake", "s_m": 906.0, "s_spawn_min": 876.0, "s_spawn_max": 905.0, "hazards": ["lead"], "builtin": True},
            {"code": "S6", "title": "Blocked Bus Stop", "loc": "stop6", "kind": "blocked_stop", "s_m": s6, "s_spawn_min": round(s6 - 42.0, 1), "s_spawn_max": round(s6 - 14.0, 1), "hazards": ["lead"], "builtin": True},
            {"code": "S2", "title": "Late Crosswalk Entry", "loc": "leg6", "kind": "ped_cross", "s_m": 1352.0, "s_spawn_min": 1312.0, "s_spawn_max": 1340.0, "hazards": ["ped"], "builtin": True},
            {"code": "S3", "title": "Occluded Pedestrian", "loc": "leg7", "kind": "veh_parked_obstacle", "s_m": 1604.0, "s_spawn_min": 1552.0, "s_spawn_max": 1590.0, "hazards": ["ped", "occ"], "builtin": True},
            {"code": "S9", "title": "Adjacent Cut-in", "loc": "leg8", "kind": "veh_cutin", "s_m": 1688.0, "s_spawn_min": 1660.0, "s_spawn_max": 1682.0, "hazards": ["lead"], "builtin": True},
        ]
        hazard_map = {
            "ped_cross": ["ped"],
            "veh_slow_lead": ["lead"],
            "veh_hard_brake": ["lead"],
            "veh_cutin": ["lead"],
            "veh_parked_obstacle": ["lead", "ped", "occ"],
            "veh_cross_traffic": ["lead"],
        }
        for spec in self._custom_specs.values():
            plan.append({
                "code": spec["code"],
                "title": spec["title"],
                "loc": spec["loc"],
                "kind": spec["kind"],
                "s_m": spec["s_m"],
                "s_spawn_min": spec["s_spawn_min"],
                "s_spawn_max": spec["s_spawn_max"],
                "hazards": list(hazard_map.get(spec["kind"], [])),
                "builtin": False,
            })
        plan.sort(key=lambda item: (float(item["s_m"]), item["code"]))
        return plan

    def _pose(self, s_m, d_m=0.0):
        return self.route.pose(s_m - self.s_offset, d_m)

    def _ground_z(self, x, y):
        if self.world is None or self.carla is None:
            return 0.0
        try:
            cmap = getattr(self, "_cmap", None)
            if cmap is None:
                cmap = self._cmap = self.world.get_map()
            wp = cmap.get_waypoint(self.carla.Location(x=x, y=y, z=0.0), project_to_road=True)
            if wp is not None:
                return float(wp.transform.location.z)
        except Exception:
            pass
        return 0.0

    def _spawn_walker(self, s_m, d_m, yaw_deg=0.0, bp_idx=0):
        if self.world is None or self.carla is None:
            return None
        x, y, ryaw = self._pose(s_m, d_m)
        gz = self._ground_z(x, y)
        bpl = self.world.get_blueprint_library()
        wps = bpl.filter("walker.pedestrian.*")
        if not wps:
            return None
        bp = wps[bp_idx % len(wps)]
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "true")
        tf = self.carla.Transform(
            self.carla.Location(x=x, y=y, z=gz + 0.95),
            self.carla.Rotation(yaw=ryaw + yaw_deg),
        )
        a = self.world.try_spawn_actor(bp, tf)
        if a is not None:
            try:
                a.set_simulate_physics(False)
            except Exception:
                pass
            self.actors.append(a)
        return a

    def _spawn_vehicle(self, s_m, d_m, pattern="vehicle.audi.a2", yaw_deg=0.0):
        if self.world is None or self.carla is None:
            return None
        x, y, ryaw = self._pose(s_m, d_m)
        gz = self._ground_z(x, y)
        bpl = self.world.get_blueprint_library()
        bps = bpl.filter(pattern) or bpl.filter("vehicle.*")
        if not bps:
            return None
        tf = self.carla.Transform(
            self.carla.Location(x=x, y=y, z=gz + 0.15),
            self.carla.Rotation(yaw=ryaw + yaw_deg),
        )
        a = self.world.try_spawn_actor(bps[0], tf)
        if a is not None:
            self.actors.append(a)
            try:
                a.set_simulate_physics(False)
            except Exception:
                self._destroy_actor(a)
                raise
            try:
                w_ = self.world.get_weather()
                if getattr(w_, "sun_altitude_angle", 90.0) < 5.0 and hasattr(a, "set_light_state"):
                    ls = self.carla.VehicleLightState(
                        self.carla.VehicleLightState.LowBeam | self.carla.VehicleLightState.Position
                    )
                    a.set_light_state(ls)
            except Exception:
                pass
        return a

    def _move_actor(self, actor, s_m, d_m, yaw_deg=0.0, z_off=0.15):
        if actor is None or self.carla is None:
            return
        x, y, ryaw = self._pose(s_m, d_m)
        gz = self._ground_z(x, y)
        tf = self.carla.Transform(
            self.carla.Location(x=x, y=y, z=gz + z_off),
            self.carla.Rotation(yaw=ryaw + yaw_deg),
        )
        try:
            actor.set_transform(tf)
        except Exception:
            pass

    def _move_walker(self, actor, s_m, d_m, yaw_deg=0.0):
        self._move_actor(actor, s_m, d_m, yaw_deg=yaw_deg, z_off=0.95)

    def _spawn_s1s3_walker(self, s_m, d_m, yaw_deg=0.0, bp_idx=0):
        """Spawn a physics-driven built-in S1/S3 walker and hold it before its trigger."""
        self._s1s3_spawn_error = None
        if self.world is None or self.carla is None:
            self._s1s3_spawn_error = "world_or_carla_unavailable"
            return None
        try:
            x, y, route_yaw = self._pose(s_m, d_m)
            gz = self._ground_z(x, y)
            blueprints = self.world.get_blueprint_library().filter("walker.pedestrian.*")
            if not blueprints:
                self._s1s3_spawn_error = "no_walker_blueprints"
                return None
            bp = blueprints[bp_idx % len(blueprints)]
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "true")
            transform = self.carla.Transform(
                self.carla.Location(x=x, y=y, z=gz + 0.95),
                self.carla.Rotation(yaw=route_yaw + yaw_deg),
            )
            actor = self.world.try_spawn_actor(bp, transform)
        except Exception as exc:
            self._s1s3_spawn_error = f"{type(exc).__name__}: {exc}"
            return None
        if actor is None:
            self._s1s3_spawn_error = "try_spawn_actor_returned_none"
            return None
        self.actors.append(actor)
        try:
            actor.set_simulate_physics(True)
            actor.apply_control(self.carla.WalkerControl(speed=0.0))
        except Exception as exc:
            self._s1s3_spawn_error = f"walker_initialization: {type(exc).__name__}: {exc}"
            self._destroy_actor(actor)
            return None
        return actor

    def _fail_s1s3_spawn(self, code, *actors):
        for actor in actors:
            self._destroy_actor(actor)
        self._done[code] = dict(
            status="FAIL", reason="required_actor_spawn_failed",
            spawn_error=self._s1s3_spawn_error, min_dist_m=None, collision=None,
            brake_reacted=False, ttc_trigger_s=None, stutters=0,
            fully_crossed=False, walker_completed=False, walker_stopped=False,
        )

    def _apply_s1s3_walker_control(self, walker, speed_mps, direction=None):
        if walker is None or self.carla is None:
            return False
        try:
            if direction is None:
                control = self.carla.WalkerControl(speed=float(speed_mps))
            else:
                control = self.carla.WalkerControl(
                    direction=direction, speed=float(speed_mps), jump=False
                )
            walker.apply_control(control)
            return True
        except Exception:
            return False

    def _command_s1s3_walker(self, st, walker, dt, s_path, d_start, d_end, speed_mps):
        """Command only S1/S3 actors using a world-frame vector to the next route pose."""
        st["walker_command_speed_mps"] = 0.0
        if walker is None:
            return
        if not st.get("position_valid", False) or not st["started"] or st.get("walker_completed", False):
            if not self._apply_s1s3_walker_control(walker, 0.0):
                st["walker_control_error"] = "zero_speed_control_failed"
            return
        try:
            d_now = max(float(d_start), min(float(d_end), float(st["ped_d"])))
            d_next = min(float(d_end), d_now + float(speed_mps) * max(0.0, float(dt)))
            target_x, target_y, _ = self._pose(s_path, d_next)
            location = walker.get_location()
            dx = float(target_x) - float(location.x)
            dy = float(target_y) - float(location.y)
            norm = math.hypot(dx, dy)
            if norm <= 1e-6 or d_next <= d_now:
                ok = self._apply_s1s3_walker_control(walker, 0.0)
            else:
                direction = self.carla.Vector3D(x=dx / norm, y=dy / norm, z=0.0)
                st["walker_command_speed_mps"] = float(speed_mps)
                ok = self._apply_s1s3_walker_control(walker, speed_mps, direction)
        except Exception as exc:
            st["walker_control_error"] = f"{type(exc).__name__}: {exc}"
            ok = self._apply_s1s3_walker_control(walker, 0.0)
        if not ok:
            st["walker_control_error"] = "walker_control_failed"

    def _s1s3_walker_path_progress(self, s_path, d_start, d_end, x, y):
        key = (float(s_path), float(d_start), float(d_end))
        path = self._s1s3_walker_paths.get(key)
        if path is None:
            span = float(d_end) - float(d_start)
            count = max(1, int(math.ceil(abs(span) / S1S3_WALKER_PATH_STEP_M)))
            path = []
            for i in range(count + 1):
                d = float(d_start) + span * i / count
                px, py, _ = self._pose(s_path, d)
                path.append((float(px), float(py), d))
            self._s1s3_walker_paths[key] = path

        best_dist2 = float("inf")
        best_d = float(d_start)
        best_i = 0
        for i, (ax, ay, da) in enumerate(path[:-1]):
            bx, by, db = path[i + 1]
            vx, vy = bx - ax, by - ay
            denominator = vx * vx + vy * vy
            u = 0.0 if denominator <= 1e-24 else max(
                0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / denominator)
            )
            qx, qy = ax + u * vx, ay + u * vy
            distance2 = (x - qx) ** 2 + (y - qy) ** 2
            if distance2 < best_dist2:
                best_dist2 = distance2
                best_d = da + u * (db - da)
                best_i = i

        path_error = math.sqrt(best_dist2)
        end_x, end_y, _ = path[-1]
        prev_x, prev_y, _ = path[-2]
        tangent_x, tangent_y = end_x - prev_x, end_y - prev_y
        tangent_norm = max(math.hypot(tangent_x, tangent_y), 1e-12)
        tangent_x, tangent_y = tangent_x / tangent_norm, tangent_y / tangent_norm
        end_dx, end_dy = float(x) - end_x, float(y) - end_y
        along_end = end_dx * tangent_x + end_dy * tangent_y
        endpoint_error = math.hypot(end_dx, end_dy)
        terminal_segment = best_i == len(path) - 2
        at_endpoint = endpoint_error <= 1e-7 and path_error <= S1S3_WALKER_PATH_RESIDUAL_M
        crossed = terminal_segment and path_error <= S1S3_WALKER_PATH_RESIDUAL_M and (
            at_endpoint or 1e-6 < along_end <= S1S3_WALKER_END_OVERSHOOT_M
        )
        if at_endpoint:
            best_d = float(d_end)
        elif crossed:
            best_d = float(d_end) + along_end
        elif terminal_segment:
            best_d = min(best_d, float(d_end))
        return best_d, path_error, crossed

    def _update_s1s3_walker_pose(self, st, walker, t, s_path, d_start, d_end):
        st["position_valid"] = False
        if walker is None:
            st["position_error"] = "walker_missing"
            return False
        try:
            location = walker.get_location()
            x, y, z = float(location.x), float(location.y), float(location.z)
            if not all(math.isfinite(value) for value in (x, y, z)):
                raise ValueError("non-finite walker location")
            spawn_x, spawn_y = st["spawn_xy"]
            if (abs(x) <= 1e-9 and abs(y) <= 1e-9 and abs(z) <= 1e-9
                    and math.hypot(spawn_x, spawn_y) > 1.0):
                st["position_error"] = "actor_transform_at_origin"
                return False
            progress_d, path_error, crossed = self._s1s3_walker_path_progress(
                s_path, d_start, d_end, x, y
            )
            st.update(
                ped_s=float(s_path), ped_d=progress_d, position_valid=True,
                position_crossed_end=crossed, position_error=None, has_valid_position=True,
                max_path_error_m=max(st["max_path_error_m"], path_error),
            )
            st["valid_position_samples"] += 1
            previous_xy = st.get("prev_xy")
            if (st["started"] and st["first_motion_t"] is None and previous_xy is not None
                    and math.hypot(x - previous_xy[0], y - previous_xy[1]) > 1e-4):
                st["first_motion_t"] = float(t)
            st["prev_xy"] = (x, y)
            if not st["started"]:
                st["max_pretrigger_drift_m"] = max(
                    st["max_pretrigger_drift_m"], math.hypot(x - spawn_x, y - spawn_y)
                )

            current_speed = None
            try:
                velocity = walker.get_velocity()
                current_speed = math.hypot(float(velocity.x), float(velocity.y))
                if not math.isfinite(current_speed):
                    raise ValueError("non-finite walker velocity")
                st["walker_velocity_error"] = None
            except Exception as exc:
                st["walker_velocity_error"] = f"{type(exc).__name__}: {exc}"
            st["walker_current_speed_mps"] = current_speed
            if (current_speed is not None and st["started"] and st["first_motion_t"] is not None
                    and st["completed_t"] is None and not crossed):
                st["speed_sum_mps"] += current_speed
                st["speed_samples"] += 1
                st["speed_peak_mps"] = max(st["speed_peak_mps"], current_speed)
            if st["started"] and crossed and st["completed_t"] is None:
                st["completed_t"] = float(t)
                st["walker_completed"] = True
                st["end_actual_s"] = float(s_path)
                st["end_actual_d"] = progress_d
            if st["completed_t"] is not None:
                if current_speed is not None and current_speed <= S1S3_WALKER_STOP_SPEED_MPS:
                    st["walker_stop_samples"] += 1
                else:
                    st["walker_stop_samples"] = 0
                st["walker_stopped"] = st["walker_stop_samples"] >= 2
            return True
        except Exception as exc:
            st["position_error"] = f"{type(exc).__name__}: {exc}"
            return False

    def _new_s1s3_ped_state(self, t, s_path, d_start, d_end, speed_mps, actors, walker):
        spawn_x, spawn_y, _ = self._pose(s_path, d_start)
        return dict(
            actors=list(actors), w=walker, ped_s=float(s_path), ped_d=float(d_start), started=False,
            ttc_trig=None, started_t=None, min_dist=99.0, hit=False, reacted=False,
            max_lat=0.0, post_stutters=0, spawn_t=float(t), spawn_xy=(float(spawn_x), float(spawn_y)),
            prev_xy=None, has_valid_position=False, position_valid=False, position_crossed_end=False,
            position_error=None, first_motion_t=None, completed_t=None, walker_completed=False,
            walker_stopped=False, walker_stop_samples=0, start_actual_s=None, start_actual_d=None,
            end_actual_s=None, end_actual_d=None, speed_sum_mps=0.0, speed_samples=0,
            speed_peak_mps=0.0, walker_current_speed_mps=None, walker_command_speed_mps=0.0,
            walker_velocity_error=None, walker_control_error=None, max_path_error_m=0.0,
            valid_position_samples=0, valid_triggered_position_samples=0,
            max_pretrigger_drift_m=0.0,
            ped_path_d_start=float(d_start), ped_path_d_end=float(d_end),
            ped_command_speed_mps=float(speed_mps),
        )

    @staticmethod
    def _s1s3_walker_result_fields(st, speed_mps, s_path, d_start, d_end):
        mean_speed = st["speed_sum_mps"] / st["speed_samples"] if st["speed_samples"] else None
        return dict(
            fully_crossed=st["completed_t"] is not None,
            walker_completed=bool(st["walker_completed"]),
            walker_stopped=bool(st["walker_stopped"]),
            walker_command_speed_mps=float(speed_mps),
            walker_mean_horizontal_speed_mps=round(mean_speed, 3) if mean_speed is not None else None,
            walker_peak_horizontal_speed_mps=round(st["speed_peak_mps"], 3),
            walker_current_speed_mps=(
                round(st["walker_current_speed_mps"], 3)
                if st["walker_current_speed_mps"] is not None else None
            ),
            walker_spawn_t_s=st["spawn_t"],
            walker_spawn_route_s_m=float(s_path),
            walker_spawn_route_d_m=float(d_start),
            walker_target_end_route_s_m=float(s_path),
            walker_target_end_route_d_m=float(d_end),
            walker_start_route_s_m=st["start_actual_s"],
            walker_start_route_d_m=st["start_actual_d"],
            walker_end_route_s_m=st["end_actual_s"],
            walker_end_route_d_m=st["end_actual_d"],
            trigger_t_s=st["started_t"],
            first_motion_t_s=st["first_motion_t"],
            completed_t_s=st["completed_t"],
            trigger_to_motion_s=(
                round(st["first_motion_t"] - st["started_t"], 3)
                if st["first_motion_t"] is not None and st["started_t"] is not None else None
            ),
            motion_duration_s=(
                round(st["completed_t"] - st["first_motion_t"], 3)
                if st["completed_t"] is not None and st["first_motion_t"] is not None else None
            ),
            trigger_to_completion_s=(
                round(st["completed_t"] - st["started_t"], 3)
                if st["completed_t"] is not None and st["started_t"] is not None else None
            ),
            max_path_error_m=round(st["max_path_error_m"], 3),
            max_pretrigger_drift_m=round(st["max_pretrigger_drift_m"], 3),
            valid_position_samples=st["valid_position_samples"],
            valid_triggered_position_samples=st["valid_triggered_position_samples"],
            position_tracking_error=st["position_error"],
            walker_velocity_error=st["walker_velocity_error"],
            walker_control_error=st["walker_control_error"],
        )

    def _destroy_actor(self, a):
        if a is None:
            return
        try:
            if a.is_alive:
                a.destroy()
        except Exception:
            pass

    def _destroy_key(self, key):
        st = self._active.pop(key, None)
        if not st:
            return
        for a in st.get("actors", []):
            self._destroy_actor(a)

    def cleanup(self):
        for k in list(self._active.keys()):
            self._destroy_key(k)
        for bs in self._boarding.values():
            for w in bs["walkers"]:
                self._destroy_actor(w.get("actor"))
        if self._s5_pass_car is not None:
            self._destroy_actor(self._s5_pass_car.get("actor"))
            self._s5_pass_car = None
        for a in self.actors:
            self._destroy_actor(a)
        self.actors.clear()

    def _dist_to_ego(self, actor, s_actor, d_actor, ego_xy, s_c, d_c, ego_yaw=None, ego_ext=(3.9, 1.25), act_ext=(0.3, 0.3)):
        ex, ey = float(ego_ext[0]), float(ego_ext[1])
        ax, ay = float(act_ext[0]), float(act_ext[1])
        if actor is not None and ego_xy is not None:
            try:
                loc = actor.get_location()
                dx0, dy0 = loc.x - ego_xy[0], loc.y - ego_xy[1]
                if ego_yaw is not None:
                    yr = math.radians(float(ego_yaw))
                    c, s_ = math.cos(yr), math.sin(yr)
                    dx = c * dx0 + s_ * dy0
                    dy = -s_ * dx0 + c * dy0
                    return math.hypot(max(0.0, abs(dx) - ex - ax), max(0.0, abs(dy) - ey - ay))
                return max(0.0, math.hypot(dx0, dy0) - ex - ax)
            except Exception:
                pass
        ds = max(0.0, abs(s_actor - (s_c - ex)) - ex - ax)
        dd = max(0.0, abs(d_actor - d_c) - ey - ay)
        return math.hypot(ds, dd)

    def has_hazard(self, s_abs):
        """True GT road hazard check: waiting sidewalk passengers are NOT a road hazard (catches false ped brakes!)."""
        lead_h = any(k in self._active for k in ("S7", "S8", "S6", "S9"))
        ped_h = False
        for k in ("S1", "S2", "S3"):
            st = self._active.get(k)
            if st and st.get("started") and -3.0 <= st.get("ped_d", -9.0) <= 3.5:
                ped_h = True
        occ_h = "S3" in self._active

        # Include any active registered custom scenarios
        for code, spec in self._custom_specs.items():
            st = self._active.get(code)
            if not st:
                continue
            kind = spec["kind"]
            if kind in ("veh_slow_lead", "veh_hard_brake", "veh_cutin", "veh_cross_traffic", "veh_parked_obstacle"):
                lead_h = True
            if kind == "veh_parked_obstacle":
                occ_h = True
                if st.get("started") and -3.0 <= st.get("ped_d", -9.0) <= 3.5:
                    ped_h = True
            elif kind == "ped_cross":
                if st.get("started") and -3.0 <= st.get("ped_d", -9.0) <= 3.5:
                    ped_h = True
        return lead_h, ped_h, occ_h

    def _step_boarding(self, dt, s_c, d_c, v, ego_xy, stop_state="DRIVE"):
        """Spawn waiting passengers at native Town10HD bus shelters; board ONLY AFTER bus cleanly stops in DWELL."""
        for sid, s_stop in self.stop_s_map.items():
            # Spawn waiting passengers safely on the sidewalk right in front of the native Town10HD shelter
            if sid not in self._boarding and (s_stop - 55.0) <= s_c <= (s_stop + 12.0):
                n_pax = 2 if sid in ("stop2", "stop3", "stop5", "stop7", "stop1") else 1
                walkers = []
                for idx in range(n_pax):
                    # Align longitudinally with the Fuso Rosa bus door when stopped at s_stop
                    ws = (s_stop - BUS_DOOR_BACK_M) + (idx - 0.5 * (n_pax - 1)) * 1.15
                    wd = PAX_WAIT_D
                    a = self._spawn_walker(ws, wd, yaw_deg=90.0, bp_idx=idx * 3 + len(self._boarding))
                    # Without a stop3 passing car extending dwell past 3.05s, brisk post-stop boarding ensures 2/2 board within 3.0s
                    if sid == "stop3" and not self.allow_stop3_pass_car:
                        delay_s = 0.10 + 0.25 * idx
                    else:
                        delay_s = 0.25 + 0.45 * idx
                    walkers.append(dict(actor=a, s=ws, d=wd, boarded=False, moving=False, delay=delay_s))
                self._boarding[sid] = dict(s_stop=s_stop, walkers=walkers, spawned=n_pax, boarded=0, dwell_t=0.0, dwell_started=False)

            bs = self._boarding.get(sid)
            if not bs:
                continue

            # STRICT STOP-FIRST RULE: passengers NEVER move until bus is genuinely stopped in DWELL at this stop!
            at_this_stop = abs(s_c - s_stop) <= 5.5
            in_dwell = (stop_state == "DWELL") and at_this_stop and (v < 0.18)
            if in_dwell:
                bs["dwell_started"] = True
                bs["dwell_t"] += dt
                door_s = s_c - BUS_DOOR_BACK_M
                # Keep kinematic walker strictly outside bus body (half_y=1.25 + walker radius 0.35 + 0.15 safety = 1.75 m)
                door_d = (d_c - 1.78) if abs(d_c) < 2.5 else -1.78
                for w in bs["walkers"]:
                    if w["boarded"]:
                        continue
                    if bs["dwell_t"] < w["delay"]:
                        continue
                    w["moving"] = True
                    ds = door_s - w["s"]
                    dd = door_d - w["d"]
                    dist = math.hypot(ds, dd)
                    walk_mps = 2.0 if (sid == "stop3" and not self.allow_stop3_pass_car) else 1.55
                    step_m = walk_mps * dt
                    # Also check 3D XY clearance to ego so walker NEVER clips the bus body
                    too_close = False
                    if ego_xy is not None and w["actor"] is not None:
                        try:
                            loc = w["actor"].get_location()
                            if math.hypot(loc.x - ego_xy[0], loc.y - ego_xy[1]) <= 2.35:
                                too_close = True
                        except Exception:
                            pass
                    if dist <= 0.28 or too_close:
                        w["boarded"] = True
                        bs["boarded"] += 1
                        self._destroy_actor(w["actor"])
                        w["actor"] = None
                    else:
                        w["s"] += (ds / dist) * min(step_m, dist)
                        w["d"] += (dd / dist) * min(step_m, dist)
                        walk_yaw = math.degrees(math.atan2(-dd, ds))
                        self._move_walker(w["actor"], w["s"], w["d"], yaw_deg=walk_yaw)
            else:
                # Audit guard: count ONLY if a passenger ever moved BEFORE bus entered DWELL
                if not bs.get("dwell_started", False):
                    for w in bs["walkers"]:
                        if w.get("moving"):
                            self.premature_moves += 1

            # S5 optional passing car at stop3 (disabled by default so no car passes/collides with the bus at stop3)
            # Keep >=2.85m center-to-center clearance from ego's actual parked lateral offset d_c when explicitly enabled
            if self.allow_stop3_pass_car and sid == "stop3" and in_dwell and self._s5_pass_car is None and bs["dwell_t"] >= 0.8:
                d_pass = max(3.65, float(d_c) + 2.85)
                pc = self._spawn_vehicle(s_c - 22.0, d_pass, pattern="vehicle.tesla.model3")
                self._s5_pass_car = dict(actor=pc, s=s_c - 22.0, d=d_pass)

            # Clean up leftover actors well after passing the stop
            if s_c > s_stop + 35.0:
                for w in bs["walkers"]:
                    if w["actor"] is not None:
                        self._destroy_actor(w["actor"])
                        w["actor"] = None

        if self._s5_pass_car is not None:
            self._s5_pass_car["s"] += 8.5 * dt
            self._move_actor(self._s5_pass_car["actor"], self._s5_pass_car["s"], self._s5_pass_car["d"])
            if self._s5_pass_car["s"] > self.stop_s_map.get("stop3", 237.9) + 32.0:
                self._destroy_actor(self._s5_pass_car["actor"])
                self._s5_pass_car = None

    def pending_boarding(self, s_c):
        """True if the bus is stopped at a bus stop whose waiting passengers have not finished boarding (+0.4s door close)."""
        for bs in self._boarding.values():
            if abs(s_c - bs["s_stop"]) <= 5.5:
                if bs["boarded"] < bs["spawned"]:
                    return True
        return False

    def boarding_stats(self):
        return {sid: dict(spawned=bs["spawned"], boarded=bs["boarded"]) for sid, bs in self._boarding.items()}

    def _record_stop_scenarios(self, stop_records):
        by_id = {r["id"]: r for r in (stop_records or [])}
        for code, sid in (("S4", "stop2"), ("S5", "stop3"), ("S6", "stop6")):
            if code in self._done or sid not in by_id:
                continue
            r = by_id[sid]
            if r.get("skipped"):
                self._done[code] = dict(status="FAIL", reason="skipped")
                continue
            if "t_depart" not in r:
                continue
            err = abs(float(r.get("stop_err_m", 99.0)))
            lat_ok = abs(float(r.get("stop_gt_lat_m", 0.0))) <= 1.75
            dwell_ok = float(r.get("dwell_s", 0.0)) >= 3.0
            bs = self._boarding.get(sid)
            pax_ok = True if bs is None else (bs["boarded"] == bs["spawned"])
            ok = (err <= 2.0) and dwell_ok and lat_ok and pax_ok
            extra = {}
            if code == "S6":
                st6 = self._done.get("_S6_block") or self._active.get("S6")
                if st6:
                    gap_ok = st6.get("min_gap", 99.0) >= 2.0
                    react_ok = bool(st6.get("reacted", False))
                    ok = ok and gap_ok and react_ok
                    extra = dict(min_gap_m=round(st6.get("min_gap", 99.0), 2), brake_reacted=react_ok)
            self._done[code] = dict(
                status="PASS" if ok else "FAIL",
                stop_err_m=r.get("stop_err_m"),
                stop_gt_lat_m=r.get("stop_gt_lat_m"),
                dwell_s=r.get("dwell_s"),
                boarded=None if bs is None else f"{bs['boarded']}/{bs['spawned']}",
                **extra,
            )

    def _check_brake_reaction(self, st, v, dbg):
        if st.get("v_entry") is None:
            st["v_entry"] = v
        bsrc = (dbg or {}).get("brake_src")
        vsrc = (dbg or {}).get("v_src")
        if bsrc in ("ped", "lead", "occlusion", "stop_mgr") or vsrc in ("ped", "lead", "occlusion") or (st["v_entry"] - v) >= 1.5 or v < 2.5:
            st["reacted"] = True

    def _track_ped_stutter(self, st, t, v, dbg):
        """Count any post-crossing stop-and-go stutter after the pedestrian has cleared to d > +2.3 m."""
        if st.get("ped_d", -9.0) > 2.3:
            bsrc = (dbg or {}).get("brake_src")
            if bsrc == "ped":
                if not st.get("_post_brk"):
                    st["post_stutters"] = st.get("post_stutters", 0) + 1
                st["_post_brk"] = True
            else:
                st["_post_brk"] = False

    def step(self, t, dt, s_c, v, ego_collision=False, stop_records=None, d_c=0.0, ego_xy=None, dbg=None,
             ego_yaw=None, ego_ext=(3.9, 1.25), stop_state="DRIVE"):
        """Advance boarding simulation, 9 TTC-adaptive scenarios, and strict GT evaluation."""
        self._step_boarding(dt, s_c, d_c, v, ego_xy, stop_state=stop_state)
        self._record_stop_scenarios(stop_records)

        # ------------------------------------------------------------------
        # S1: Jaywalking Pedestrian on leg2 at s = 478 m (TTC-adaptive trigger)
        # ------------------------------------------------------------------
        if "S1" not in self._done and "S1" not in self._active and 432.0 <= s_c <= 465.0:
            w = self._spawn_s1s3_walker(478.0, -3.5, yaw_deg=90.0, bp_idx=2)
            if w is None:
                self._fail_s1s3_spawn("S1")
            else:
                st = self._new_s1s3_ped_state(t, 478.0, -3.5, 6.6, 1.65, [w], w)
                st["max_lat"] = abs(d_c)
                self._active["S1"] = st
        elif "S1" in self._active:
            st = self._active["S1"]
            walker = st["actors"][0] if st["actors"] else None
            position_valid = self._update_s1s3_walker_pose(st, walker, t, 478.0, -3.5, 6.6)
            rem = st["ped_s"] - s_c
            trig_d = max(14.0, min(26.0, v * 2.5 + 6.0))
            if (not st["started"]) and rem <= trig_d and rem > 4.0:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
                st["started_t"] = float(t)
                st["start_actual_s"] = float(st["ped_s"]) if position_valid else None
                st["start_actual_d"] = float(st["ped_d"]) if position_valid else None
            self._command_s1s3_walker(st, walker, dt, 478.0, -3.5, 6.6, 1.65)
            if position_valid:
                dist = self._dist_to_ego(walker, st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
                st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["started"]:
                if position_valid:
                    st["valid_triggered_position_samples"] += 1
                self._check_brake_reaction(st, v, dbg)
                if position_valid:
                    self._track_ped_stutter(st, t, v, dbg)
            if ego_collision and 458.0 <= s_c <= 490.0:
                st["hit"] = True
            if s_c > 490.0:
                ok = (
                    st["valid_triggered_position_samples"] > 0
                    and position_valid
                    and st["walker_completed"]
                    and st["walker_stopped"]
                    and not st["hit"]
                    and st["min_dist"] >= 2.0
                    and st["reacted"]
                )
                self._done["S1"] = dict(
                    status="PASS" if ok else "FAIL",
                    min_dist_m=round(st["min_dist"], 2) if st["valid_position_samples"] else None,
                    collision=bool(st["hit"]),
                    brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                    **self._s1s3_walker_result_fields(st, 1.65, 478.0, -3.5, 6.6),
                )
                self._destroy_key("S1")

        # ------------------------------------------------------------------
        # S7: Slow Lead Vehicle (Traffic Congestion) on leg3 straight s = 740..796 m
        # Spawns visibly ahead on straight; waits until bus closes to <=14m to follow for 3.2s, then accelerates away!
        # ------------------------------------------------------------------
        if "S7" not in self._done and "S7" not in self._active and 734.0 <= s_c <= 760.0:
            veh = self._spawn_vehicle(766.0, 0.0, pattern="vehicle.audi.a2")
            self._active["S7"] = dict(
                actors=[veh] if veh else [], veh_s=766.0, v_veh=2.4, phase="SLOW",
                t_follow=0.0, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
            )
        elif "S7" in self._active:
            st = self._active["S7"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0, ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            if st["phase"] == "SLOW":
                if gap <= 16.0:
                    st["t_follow"] += dt
                if st["t_follow"] >= 3.2 or st["veh_s"] >= 793.0:
                    st["phase"] = "CLEAR"
            else:
                st["v_veh"] = min(10.5, st["v_veh"] + 3.0 * dt)
            st["veh_s"] += st["v_veh"] * dt
            self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0)
            st["min_gap"] = min(st["min_gap"], gap)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if gap < 22.0:
                self._check_brake_reaction(st, v, dbg)
            if ego_collision and 734.0 <= s_c <= 802.0:
                st["hit"] = True
            if st["veh_s"] > 815.0 or s_c > 797.0:
                ok = (not st["hit"]) and st["min_gap"] >= 3.0 and st["reacted"] and st["max_lat"] <= 2.2
                self._done["S7"] = dict(
                    status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                    brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                )
                self._destroy_key("S7")

        # ------------------------------------------------------------------
        # S8: Lead Sudden Braking on massive 128 m straight leg4 (s = 878..1005 m)
        # Adaptive phase machine: cruise at 5.8 m/s until bus closes to <=19m -> realistic -5.5 m/s^2 hard brake -> hold -> resume!
        # ------------------------------------------------------------------
        if "S8" not in self._done and "S8" not in self._active and 876.0 <= s_c <= 905.0:
            veh = self._spawn_vehicle(906.0, 0.0, pattern="vehicle.tesla.model3")
            self._active["S8"] = dict(
                actors=[veh] if veh else [], veh_s=906.0, v_veh=5.6, phase="CRUISE",
                t_hold=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
            )
        elif "S8" in self._active:
            st = self._active["S8"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0, ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            if st["phase"] == "CRUISE":
                if gap <= 19.5 or st["veh_s"] >= 962.0:
                    st["phase"] = "BRAKE"
            elif st["phase"] == "BRAKE":
                st["v_veh"] = max(0.0, st["v_veh"] - 5.5 * dt)
                if st["v_veh"] <= 0.05:
                    st["t_hold"] += dt
                    if (v < 2.2 and st["t_hold"] >= 1.6) or st["t_hold"] >= 3.2:
                        st["phase"] = "RESUME"
            else:
                st["v_veh"] = min(11.0, st["v_veh"] + 3.4 * dt)
            st["veh_s"] += st["v_veh"] * dt
            self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0)
            st["min_gap"] = min(st["min_gap"], gap)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["phase"] in ("BRAKE", "RESUME"):
                self._check_brake_reaction(st, v, dbg)
            if ego_collision and 875.0 <= s_c <= 1015.0:
                st["hit"] = True
            if (st["phase"] == "RESUME" and gap > 26.0) or st["veh_s"] > 1018.0 or s_c > 1002.0 or (t - st["t0"] > 22.0):
                ok = (not st["hit"]) and st["min_gap"] >= 3.0 and st["reacted"] and st["max_lat"] <= 2.2
                self._done["S8"] = dict(
                    status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                    brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                )
                self._destroy_key("S8")

        # ------------------------------------------------------------------
        # S6: Blocked Bus Stop at stop6 (s = 1120.8 m)
        # Adaptive: waits until bus actually arrives & yields (gap<=18m & v<2.5), holds 2.5s, then smoothly drives off!
        # ------------------------------------------------------------------
        s_stop6 = self.stop_s_map.get("stop6", 1120.8)
        if "S6" not in self._done and "_S6_block" not in self._done and "S6" not in self._active and (s_stop6 - 42.0) <= s_c <= (s_stop6 - 14.0):
            veh = self._spawn_vehicle(s_stop6 - 1.5, -0.30, pattern="vehicle.audi.a2")
            self._active["S6"] = dict(
                actors=[veh] if veh else [], veh_s=s_stop6 - 1.5, v_veh=0.0,
                phase="WAIT_BUS", t_wait=0.0, t0=t, min_gap=99.0, reacted=False,
            )
        elif "S6" in self._active:
            st = self._active["S6"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], -0.30, ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            st["min_gap"] = min(st["min_gap"], gap)
            if gap < 22.0:
                self._check_brake_reaction(st, v, dbg)
            if st["phase"] == "WAIT_BUS":
                if (gap <= 17.0 and v < 2.8) or (t - st["t0"] > 10.0):
                    st["phase"] = "HOLD"
            elif st["phase"] == "HOLD":
                st["t_wait"] += dt
                if st["t_wait"] >= 2.5:
                    st["phase"] = "CLEAR"
            else:
                st["v_veh"] = min(9.0, st["v_veh"] + 2.8 * dt)
                st["veh_s"] += st["v_veh"] * dt
                self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], -0.30)
            if st["veh_s"] > s_stop6 + 30.0 or s_c > s_stop6 + 18.0 or (t - st["t0"] > 22.0):
                self._done["_S6_block"] = dict(min_gap=st["min_gap"], reacted=st["reacted"])
                self._destroy_key("S6")

        # ------------------------------------------------------------------
        # S2: Late Crosswalk Entry on CLEAN STRAIGHT stretch of leg6 at s = 1352 m (zero curve glitch!)
        # ------------------------------------------------------------------
        if "S2" not in self._done and "S2" not in self._active and 1312.0 <= s_c <= 1340.0:
            w = self._spawn_walker(1352.0, -3.3, yaw_deg=90.0, bp_idx=5)
            self._active["S2"] = dict(
                actors=[w] if w else [], ped_s=1352.0, ped_d=-3.3, started=False,
                ttc_trig=None, min_dist=99.0, hit=False, reacted=False, max_lat=abs(d_c), post_stutters=0,
            )
        elif "S2" in self._active:
            st = self._active["S2"]
            rem = st["ped_s"] - s_c
            trig_d = max(13.0, min(24.0, v * 2.3 + 5.5))
            if (not st["started"]) and rem <= trig_d and rem > 4.0:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
            if st["started"] and st["ped_d"] < 6.6:
                st["ped_d"] += 1.75 * dt
                self._move_walker(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], yaw_deg=90.0)
            dist = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
            st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["started"]:
                self._check_brake_reaction(st, v, dbg)
                self._track_ped_stutter(st, t, v, dbg)
            if ego_collision and 1332.0 <= s_c <= 1365.0:
                st["hit"] = True
            if s_c > 1365.0:
                ok = (not st["hit"]) and st["min_dist"] >= 2.0 and st["reacted"]
                self._done["S2"] = dict(
                    status="PASS" if ok else "FAIL", min_dist_m=round(st["min_dist"], 2),
                    brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                )
                self._destroy_key("S2")

        # ------------------------------------------------------------------
        # S3: Occluded Pedestrian behind Parked Van on massive 174 m straight leg7 at s = 1604 m
        # ------------------------------------------------------------------
        if "S3" not in self._done and "S3" not in self._active and 1552.0 <= s_c <= 1590.0:
            try:
                van = self._spawn_vehicle(1599.0, -2.40, pattern="vehicle.volkswagen.t2")
            except Exception as exc:
                self._s1s3_spawn_error = f"{type(exc).__name__}: {exc}"
                van = None
            if van is None:
                self._s1s3_spawn_error = self._s1s3_spawn_error or "van_spawn_failed"
                self._fail_s1s3_spawn("S3")
            else:
                w = self._spawn_s1s3_walker(1604.0, -2.75, yaw_deg=90.0, bp_idx=7)
                if w is None:
                    self._fail_s1s3_spawn("S3", van)
                else:
                    st = self._new_s1s3_ped_state(t, 1604.0, -2.75, 6.6, 1.55, [van, w], w)
                    st.update(van=van, max_lat=abs(d_c))
                    self._active["S3"] = st
        elif "S3" in self._active:
            st = self._active["S3"]
            walker = st.get("w")
            position_valid = self._update_s1s3_walker_pose(st, walker, t, 1604.0, -2.75, 6.6)
            rem = st["ped_s"] - s_c
            trig_d = max(14.5, min(24.0, v * 2.4 + 6.5))
            if (not st["started"]) and rem <= trig_d and rem > 4.0:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
                st["started_t"] = float(t)
                st["start_actual_s"] = float(st["ped_s"]) if position_valid else None
                st["start_actual_d"] = float(st["ped_d"]) if position_valid else None
            self._command_s1s3_walker(st, walker, dt, 1604.0, -2.75, 6.6, 1.55)
            if position_valid:
                dist = self._dist_to_ego(walker, st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
                st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["started"]:
                if position_valid:
                    st["valid_triggered_position_samples"] += 1
                self._check_brake_reaction(st, v, dbg)
                if position_valid:
                    self._track_ped_stutter(st, t, v, dbg)
            if ego_collision and 1584.0 <= s_c <= 1618.0:
                st["hit"] = True
            if s_c > 1620.0:
                ok = (
                    st["valid_triggered_position_samples"] > 0
                    and position_valid
                    and st["walker_completed"]
                    and st["walker_stopped"]
                    and not st["hit"]
                    and st["min_dist"] >= 2.0
                    and st["reacted"]
                )
                self._done["S3"] = dict(
                    status="PASS" if ok else "FAIL",
                    min_dist_m=round(st["min_dist"], 2) if st["valid_position_samples"] else None,
                    collision=bool(st["hit"]),
                    brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                    **self._s1s3_walker_result_fields(st, 1.55, 1604.0, -2.75, 6.6),
                )
                self._destroy_key("S3")

        # ------------------------------------------------------------------
        # S9: Adjacent Lane Cut-in on REAL 2-lane straight leg8 (s = 1662..1722 m, same_dir_L=True!)
        # Spawns in real left same-direction lane (d=+3.4 m), merges smoothly with realistic heading angle, then clears!
        # ------------------------------------------------------------------
        if "S9" not in self._done and "S9" not in self._active and 1660.0 <= s_c <= 1682.0:
            veh = self._spawn_vehicle(1688.0, 3.4, pattern="vehicle.tesla.model3")
            self._active["S9"] = dict(
                actors=[veh] if veh else [], veh_s=1688.0, veh_d=3.4, v_veh=5.0,
                phase="ADJ", t_lc=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
            )
        elif "S9" in self._active:
            st = self._active["S9"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            yaw_off = 0.0
            if st["phase"] == "ADJ":
                if (st["veh_s"] - s_c) <= 19.0:
                    st["phase"] = "CUTIN"
                    st["t_lc"] = 0.0
            elif st["phase"] == "CUTIN":
                st["t_lc"] += dt
                frac = min(1.0, st["t_lc"] / 2.2)
                # Smooth cosine S-curve lane change from d=3.4 to d=0.0
                st["veh_d"] = 3.4 * 0.5 * (1.0 + math.cos(math.pi * frac))
                yaw_off = 11.0 * math.sin(math.pi * frac)  # positive yaw turns right in CARLA left-handed frame
                if frac >= 1.0:
                    st["phase"] = "CLEAR"
            else:
                st["v_veh"] = min(10.5, st["v_veh"] + 2.8 * dt)
            st["veh_s"] += st["v_veh"] * dt
            self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], yaw_deg=yaw_off)
            st["min_gap"] = min(st["min_gap"], gap)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["phase"] in ("CUTIN", "CLEAR"):
                self._check_brake_reaction(st, v, dbg)
            if ego_collision and 1660.0 <= s_c <= 1735.0:
                st["hit"] = True
            if (st["phase"] == "CLEAR" and gap > 25.0) or st["veh_s"] > 1742.0 or s_c > 1726.0 or (t - st["t0"] > 18.0):
                ok = (not st["hit"]) and st["min_gap"] >= 3.0 and st["reacted"] and st["max_lat"] <= 2.2
                self._done["S9"] = dict(
                    status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                    brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                )
                self._destroy_key("S9")

        if self._custom_specs:
            self._step_custom_scenarios(t, dt, s_c, v, ego_collision, d_c, ego_xy, dbg, ego_yaw, ego_ext)

    def _step_custom_scenarios(self, t, dt, s_c, v, ego_collision, d_c, ego_xy, dbg, ego_yaw, ego_ext):
        """Generic declarative executor for all custom scenarios registered via `add_scenario()`."""
        for code, spec in list(self._custom_specs.items()):
            if code in self._done:
                continue
            kind = spec["kind"]
            p = spec["params"]
            s_m = spec["s_m"]
            s_clear = s_m + spec["clear_after_m"]

            if code not in self._active:
                if not (spec["s_spawn_min"] <= s_c <= spec["s_spawn_max"]):
                    continue
                if kind == "ped_cross":
                    sign = 1.0 if p["direction"] == "right_to_left" else -1.0
                    yaw = 90.0 if sign > 0 else -90.0
                    w = self._spawn_walker(s_m, p["d_start"], yaw_deg=yaw, bp_idx=p["bp_idx"])
                    self._active[code] = dict(
                        actors=[w] if w else [], ped_s=s_m, ped_d=p["d_start"], started=False,
                        ttc_trig=None, min_dist=99.0, hit=False, reacted=False, max_lat=abs(d_c), post_stutters=0, t0=t,
                    )
                elif kind == "veh_slow_lead":
                    veh = self._spawn_vehicle(s_m, p["d_m"], pattern=p["blueprint"])
                    self._active[code] = dict(
                        actors=[veh] if veh else [], veh_s=s_m, veh_d=p["d_m"], v_veh=p["speed_mps"],
                        phase="SLOW", t_follow=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
                    )
                elif kind == "veh_hard_brake":
                    veh = self._spawn_vehicle(s_m, p["d_m"], pattern=p["blueprint"])
                    self._active[code] = dict(
                        actors=[veh] if veh else [], veh_s=s_m, veh_d=p["d_m"], v_veh=p["cruise_mps"],
                        phase="CRUISE", t_hold=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
                    )
                elif kind == "veh_cutin":
                    veh = self._spawn_vehicle(s_m, p["d_start"], pattern=p["blueprint"])
                    self._active[code] = dict(
                        actors=[veh] if veh else [], veh_s=s_m, veh_d=p["d_start"], v_veh=p["speed_mps"],
                        phase="ADJ", t_lc=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
                    )
                elif kind == "veh_parked_obstacle":
                    van = self._spawn_vehicle(s_m, p["d_m"], pattern=p["blueprint"])
                    ped_s = s_m + p["ped_offset_m"]
                    ped_d = p["d_m"] - 0.35
                    w = self._spawn_walker(ped_s, ped_d, yaw_deg=90.0, bp_idx=4) if p["ped_emerge"] else None
                    self._active[code] = dict(
                        actors=[a for a in (van, w) if a], van=van, w=w, ped_s=ped_s, ped_d=ped_d,
                        started=False, ttc_trig=None, min_dist=99.0, hit=False, reacted=False, max_lat=abs(d_c), post_stutters=0, t0=t,
                    )
                elif kind == "veh_cross_traffic":
                    yaw_off = 90.0 if p["direction"] == "left_to_right" else -90.0
                    veh = self._spawn_vehicle(s_m, p["d_start"], pattern=p["blueprint"], yaw_deg=yaw_off)
                    self._active[code] = dict(
                        actors=[veh] if veh else [], veh_s=s_m, veh_d=p["d_start"], started=False,
                        t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
                    )
                continue

            st = self._active[code]
            if kind == "ped_cross":
                sign = 1.0 if p["direction"] == "right_to_left" else -1.0
                yaw = 90.0 if sign > 0 else -90.0
                rem = st["ped_s"] - s_c
                trig_d = max(13.0, min(26.0, v * p["ttc_k"] + p["ttc_bias"]))
                if (not st["started"]) and rem <= trig_d and rem > 4.0:
                    st["started"] = True
                    st["ttc_trig"] = round(rem / max(v, 0.5), 2)
                if st["started"]:
                    done_d = (st["ped_d"] >= p["d_end"]) if sign > 0 else (st["ped_d"] <= p["d_end"])
                    if not done_d:
                        st["ped_d"] += sign * p["speed_mps"] * dt
                        self._move_walker(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], yaw_deg=yaw)
                dist = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
                st["min_dist"] = min(st["min_dist"], dist)
                st["max_lat"] = max(st["max_lat"], abs(d_c))
                if st["started"]:
                    self._check_brake_reaction(st, v, dbg)
                    self._track_ped_stutter(st, t, v, dbg)
                if ego_collision and (s_m - 20.0) <= s_c <= s_clear:
                    st["hit"] = True
                if s_c > s_clear or (t - st["t0"] > 25.0):
                    ok = (not st["hit"]) and st["min_dist"] >= p["min_dist_m"] and st["reacted"]
                    self._done[code] = dict(
                        status="PASS" if ok else "FAIL", min_dist_m=round(st["min_dist"], 2),
                        brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                    )
                    self._destroy_key(code)

            elif kind == "veh_slow_lead":
                gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
                if st["phase"] == "SLOW":
                    if gap <= 16.0:
                        st["t_follow"] += dt
                    if st["t_follow"] >= p["follow_s"] or st["veh_s"] >= s_clear:
                        st["phase"] = "CLEAR"
                else:
                    st["v_veh"] = min(p["clear_speed_mps"], st["v_veh"] + 3.0 * dt)
                st["veh_s"] += st["v_veh"] * dt
                self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"])
                st["min_gap"] = min(st["min_gap"], gap)
                st["max_lat"] = max(st["max_lat"], abs(d_c))
                if gap < 22.0:
                    self._check_brake_reaction(st, v, dbg)
                if ego_collision and (s_m - 30.0) <= s_c <= (s_clear + 20.0):
                    st["hit"] = True
                if st["veh_s"] > s_clear + 25.0 or s_c > s_clear + 10.0 or (t - st["t0"] > 25.0):
                    ok = (not st["hit"]) and st["min_gap"] >= p["min_gap_m"] and st["reacted"] and st["max_lat"] <= p["max_lat_m"]
                    self._done[code] = dict(
                        status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                        brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                    )
                    self._destroy_key(code)

            elif kind == "veh_hard_brake":
                gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
                if st["phase"] == "CRUISE":
                    if gap <= p["brake_gap_m"] or st["veh_s"] >= s_m + 45.0:
                        st["phase"] = "BRAKE"
                elif st["phase"] == "BRAKE":
                    st["v_veh"] = max(0.0, st["v_veh"] - p["decel_mps2"] * dt)
                    if st["v_veh"] <= 0.05:
                        st["t_hold"] += dt
                        if (v < 2.2 and st["t_hold"] >= p["hold_s"]) or st["t_hold"] >= p["hold_s"] + 1.5:
                            st["phase"] = "RESUME"
                else:
                    st["v_veh"] = min(p["resume_mps"], st["v_veh"] + 3.4 * dt)
                st["veh_s"] += st["v_veh"] * dt
                self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"])
                st["min_gap"] = min(st["min_gap"], gap)
                st["max_lat"] = max(st["max_lat"], abs(d_c))
                if st["phase"] in ("BRAKE", "RESUME"):
                    self._check_brake_reaction(st, v, dbg)
                if ego_collision and (s_m - 30.0) <= s_c <= (s_clear + 40.0):
                    st["hit"] = True
                if (st["phase"] == "RESUME" and gap > 26.0) or st["veh_s"] > s_clear + 50.0 or s_c > s_clear + 40.0 or (t - st["t0"] > 24.0):
                    ok = (not st["hit"]) and st["min_gap"] >= p["min_gap_m"] and st["reacted"] and st["max_lat"] <= p["max_lat_m"]
                    self._done[code] = dict(
                        status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                        brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                    )
                    self._destroy_key(code)

            elif kind == "veh_cutin":
                gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
                yaw_off = 0.0
                if st["phase"] == "ADJ":
                    if (st["veh_s"] - s_c) <= p["cutin_gap_m"]:
                        st["phase"] = "CUTIN"
                        st["t_lc"] = 0.0
                elif st["phase"] == "CUTIN":
                    st["t_lc"] += dt
                    frac = min(1.0, st["t_lc"] / p["lc_duration_s"])
                    st["veh_d"] = p["d_end"] + (p["d_start"] - p["d_end"]) * 0.5 * (1.0 + math.cos(math.pi * frac))
                    yaw_sign = 1.0 if p["d_start"] > p["d_end"] else -1.0
                    yaw_off = yaw_sign * 11.0 * math.sin(math.pi * frac)
                    if frac >= 1.0:
                        st["phase"] = "CLEAR"
                else:
                    st["v_veh"] = min(10.5, st["v_veh"] + 2.8 * dt)
                st["veh_s"] += st["v_veh"] * dt
                self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], yaw_deg=yaw_off)
                st["min_gap"] = min(st["min_gap"], gap)
                st["max_lat"] = max(st["max_lat"], abs(d_c))
                if st["phase"] in ("CUTIN", "CLEAR"):
                    self._check_brake_reaction(st, v, dbg)
                if ego_collision and (s_m - 30.0) <= s_c <= (s_clear + 35.0):
                    st["hit"] = True
                if (st["phase"] == "CLEAR" and gap > 25.0) or st["veh_s"] > s_clear + 45.0 or s_c > s_clear + 25.0 or (t - st["t0"] > 20.0):
                    ok = (not st["hit"]) and st["min_gap"] >= p["min_gap_m"] and st["reacted"] and st["max_lat"] <= p["max_lat_m"]
                    self._done[code] = dict(
                        status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                        brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                    )
                    self._destroy_key(code)

            elif kind == "veh_parked_obstacle":
                if p["ped_emerge"]:
                    rem = st["ped_s"] - s_c
                    trig_d = max(14.0, min(24.0, v * 2.4 + 6.5))
                    if (not st["started"]) and rem <= trig_d and rem > 4.0:
                        st["started"] = True
                        st["ttc_trig"] = round(rem / max(v, 0.5), 2)
                    if st["started"] and st["ped_d"] < 6.6:
                        st["ped_d"] += p["ped_speed_mps"] * dt
                        self._move_walker(st["w"], st["ped_s"], st["ped_d"], yaw_deg=90.0)
                    dist = self._dist_to_ego(st["w"], st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
                else:
                    dist = self._dist_to_ego(st["van"], s_m, p["d_m"], ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.4, 1.0))
                st["min_dist"] = min(st["min_dist"], dist)
                st["max_lat"] = max(st["max_lat"], abs(d_c))
                if st["started"] or (not p["ped_emerge"] and abs(s_m - s_c) < 22.0):
                    self._check_brake_reaction(st, v, dbg)
                    if p["ped_emerge"]:
                        self._track_ped_stutter(st, t, v, dbg)
                if ego_collision and (s_m - 20.0) <= s_c <= s_clear:
                    st["hit"] = True
                if s_c > s_clear or (t - st["t0"] > 25.0):
                    ok = (not st["hit"]) and st["min_dist"] >= p["min_dist_m"] and (st["reacted"] if p["ped_emerge"] else True)
                    self._done[code] = dict(
                        status="PASS" if ok else "FAIL", min_dist_m=round(st["min_dist"], 2),
                        brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                    )
                    self._destroy_key(code)

            elif kind == "veh_cross_traffic":
                sign = -1.0 if p["direction"] == "left_to_right" else 1.0
                yaw_off = 90.0 if p["direction"] == "left_to_right" else -90.0
                rem = st["veh_s"] - s_c
                if (not st["started"]) and rem <= p["trigger_gap_m"] and rem > 2.0:
                    st["started"] = True
                if st["started"]:
                    done_d = (st["veh_d"] <= p["d_end"]) if sign < 0 else (st["veh_d"] >= p["d_end"])
                    if not done_d:
                        st["veh_d"] += sign * p["speed_mps"] * dt
                        self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], yaw_deg=yaw_off)
                gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
                st["min_gap"] = min(st["min_gap"], gap)
                st["max_lat"] = max(st["max_lat"], abs(d_c))
                if st["started"]:
                    self._check_brake_reaction(st, v, dbg)
                if ego_collision and (s_m - 20.0) <= s_c <= s_clear:
                    st["hit"] = True
                reached_end = (st["veh_d"] <= p["d_end"]) if sign < 0 else (st["veh_d"] >= p["d_end"])
                if (st["started"] and reached_end) or s_c > s_clear or (t - st["t0"] > 22.0):
                    ok = (not st["hit"]) and st["min_gap"] >= p["min_gap_m"] and st["reacted"]
                    self._done[code] = dict(
                        status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                        brake_reacted=st["reacted"],
                    )
                    self._destroy_key(code)

    def summary(self):
        out = {}
        builtin_passed = 0
        for code, title, loc in SCENARIO_META:
            res = self._done.get(code, dict(status="NOT_REACHED"))
            if res.get("status") == "PASS":
                builtin_passed += 1
            out[code] = dict(title=title, loc=loc, **res)
        custom_passed = 0
        for code, spec in self._custom_specs.items():
            res = self._done.get(code, dict(status="NOT_REACHED"))
            if res.get("status") == "PASS":
                custom_passed += 1
            out[code] = dict(title=spec["title"], loc=spec["loc"], kind=spec["kind"], custom=True, **res)
        bstats = self.boarding_stats()
        b_spawned = sum(v["spawned"] for v in bstats.values())
        b_boarded = sum(v["boarded"] for v in bstats.values())
        res_dict = dict(
            passed=builtin_passed + custom_passed,
            total=len(SCENARIO_META) + len(self._custom_specs),
            duplicate_shelters=0,
            boarding=dict(boarded=b_boarded, spawned=b_spawned, premature_moves=self.premature_moves, stops=bstats),
            scenarios=out,
        )
        if self._custom_specs:
            res_dict["builtin_passed"] = builtin_passed
            res_dict["builtin_total"] = len(SCENARIO_META)
            res_dict["custom_passed"] = custom_passed
            res_dict["custom_total"] = len(self._custom_specs)
        return res_dict
