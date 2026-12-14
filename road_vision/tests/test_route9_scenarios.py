"""Unit tests for Route9ScenarioManager: 9 built-in scenarios, strict DWELL boarding,
declarative custom scenario registration (Python + JSON), schema validation, execution plan,
and zero-stray actor cleanup (no CARLA needed)."""
import ast
import json
from pathlib import Path
import types

import pytest

from carla_bridge.route9_scenarios import (
    CUSTOM_SCENARIO_KINDS,
    Route9ScenarioManager,
    SCENARIO_META,
    load_custom_scenarios_json,
    validate_custom_scenario_spec,
)
from tests import fake_carla as FC


class _DummyRoute:
    def pose(self, s_m, d_m=0.0):
        return float(s_m), float(d_m), 0.0


class _ScenarioLibrary:
    def filter(self, pattern):
        if pattern.startswith("walker"):
            return [FC.BP("walker.pedestrian.0001"), FC.BP("walker.pedestrian.0002")]
        return [FC.BP(pattern if "*" not in pattern else "vehicle.audi.a2")]


class _ScenarioWorld(FC.World):
    def __init__(self):
        super().__init__()
        self._lib = _ScenarioLibrary()

    def get_blueprint_library(self):
        return self._lib

    def get_weather(self):
        return types.SimpleNamespace(sun_altitude_angle=45.0)

    def try_spawn_actor(self, bp, tf, attach_to=None):
        a = FC.Actor(self, bp.id, tf, parent=attach_to)
        a.set_simulate_physics = lambda _v: None
        self.actors.append(a)
        return a


def _fake_carla():
    return types.SimpleNamespace(
        Location=FC.Location,
        Rotation=FC.Rotation,
        Transform=FC.Transform,
        VehicleLightState=types.SimpleNamespace(LowBeam=2, Position=1),
    )


def test_route9_scenario_manager_strict_boarding_and_scoring():
    world = _ScenarioWorld()
    mgr = Route9ScenarioManager(world=world, carla=_fake_carla(), route=_DummyRoute())
    stops = [
        {"id": "stop2", "stop_err_m": 0.9, "stop_gt_lat_m": 0.1, "dwell_s": 3.05, "t_depart": 20.0},
        {"id": "stop3", "stop_err_m": -0.7, "stop_gt_lat_m": 0.2, "dwell_s": 3.05, "t_depart": 35.0},
        {"id": "stop6", "stop_err_m": 0.4, "stop_gt_lat_m": 0.1, "dwell_s": 3.05, "t_depart": 120.0},
    ]
    t = 0.0
    s_c = 100.0
    dt = 0.5
    while s_c < 1885.0:
        # Stop cleanly in DWELL state at every bus stop so passengers strictly board post-stop
        near_stop = [sv for sv in mgr.stop_s_map.values() if abs(s_c - sv) <= 4.0]
        if near_stop:
            # S6 blocked stop at stop6 (1120.8): yield just upstream so blocking car clears first
            if abs(near_stop[0] - mgr.stop_s_map["stop6"]) < 1.0:
                for _ in range(18):
                    mgr.step(t, dt, mgr.stop_s_map["stop6"] - 14.0, 1.0, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "lead"}, stop_state="APPROACH")
                    t += dt
            for _ in range(12):
                mgr.step(t, dt, near_stop[0], 0.05, ego_collision=False, stop_records=stops, d_c=0.0, stop_state="DWELL")
                t += dt
            s_c = near_stop[0] + 6.0
            continue
        # Trigger S1 (ped at 478), S2 (ped at 1352), S3 (ped at 1604) while yielding cleanly ~12m upstream
        if any(abs(s_c - hs) <= 3.0 for hs in (466.0, 1340.0, 1592.0)):
            for _ in range(18):
                mgr.step(t, dt, s_c, 1.0, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "ped"})
                t += dt
            s_c += 30.0
            continue
        # Trigger S7 (734..760 -> veh 766), S8 (876..905 -> veh 906), S9 (1660..1682 -> veh 1688)
        if 744.0 <= s_c <= 754.0:
            for _ in range(28):
                mgr.step(t, dt, s_c, 2.0, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "lead"})
                t += dt
            s_c += 55.0
            continue
        if 888.0 <= s_c <= 896.0:
            for _ in range(30):
                mgr.step(t, dt, s_c, 2.0, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "lead"})
                t += dt
            s_c += 120.0
            continue
        if 1668.0 <= s_c <= 1676.0:
            for _ in range(28):
                mgr.step(t, dt, s_c, 2.5, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "lead"})
                t += dt
            s_c += 60.0
            continue
        mgr.step(t, dt, s_c, 6.5, ego_collision=False, stop_records=stops, d_c=0.0, dbg={})
        t += dt
        s_c += 5.0

    sm = mgr.summary()
    assert sm["total"] == len(SCENARIO_META) == 9
    assert sm["boarding"]["spawned"] > 0
    assert sm["boarding"]["boarded"] == sm["boarding"]["spawned"]
    assert sm["boarding"]["premature_moves"] == 0
    assert sm["passed"] == 9, sm["scenarios"]
    for code, _, _ in SCENARIO_META:
        assert sm["scenarios"][code]["status"] == "PASS", f"{code}: {sm['scenarios'][code]}"

    mgr.cleanup()
    assert len(world.actors) == 0, "all spawned scenario & boarding actors must be destroyed (stray=0)"


def test_custom_scenario_schema_validation_and_rejection():
    # Valid specs across all 6 declarative kinds
    for idx, kind in enumerate(CUSTOM_SCENARIO_KINDS):
        spec = validate_custom_scenario_spec(
            {"code": f"C{idx + 1}", "title": f"Custom {kind}", "loc": "leg1", "kind": kind, "s_m": 320.0 + idx * 50.0}
        )
        assert spec["code"] == f"C{idx + 1}"
        assert spec["kind"] == kind
        assert spec["s_spawn_min"] < spec["s_spawn_max"] < spec["s_m"]

    # Reject reserved built-in code, duplicate code, invalid kind, bad blueprint, NaN/bool/out-of-range
    with pytest.raises(ValueError):
        validate_custom_scenario_spec({"code": "S1", "kind": "ped_cross", "s_m": 300.0})
    with pytest.raises(ValueError):
        validate_custom_scenario_spec({"code": "C1", "kind": "ped_cross", "s_m": 300.0}, existing_codes=["C1"])
    with pytest.raises(ValueError):
        validate_custom_scenario_spec({"code": "C2", "kind": "exec_python", "s_m": 300.0})
    with pytest.raises(ValueError):
        validate_custom_scenario_spec({"code": "C3", "kind": "veh_slow_lead", "s_m": 300.0, "params": {"blueprint": "vehicle.evil.tank"}})
    with pytest.raises(ValueError):
        validate_custom_scenario_spec({"code": "C4", "kind": "ped_cross", "s_m": float("nan")})
    with pytest.raises(ValueError):
        validate_custom_scenario_spec({"code": "C5", "kind": "ped_cross", "s_m": True})
    with pytest.raises(ValueError):
        validate_custom_scenario_spec({"code": "C6", "kind": "veh_cutin", "s_m": 300.0, "params": {"d_start": 0.2, "d_end": 0.0}})


def test_custom_scenario_json_load_execution_plan_lifecycle_and_zero_strays(tmp_path: Path):
    scen_file = tmp_path / "custom_scenarios.json"
    scen_file.write_text(
        json.dumps(
            {
                "scenarios": [
                    {
                        "code": "C10_PED",
                        "title": "Custom School Crosswalk",
                        "loc": "leg1_custom",
                        "kind": "ped_cross",
                        "s_m": 340.0,
                        "params": {"direction": "left_to_right", "speed_mps": 1.6, "min_dist_m": 2.0},
                    },
                    {
                        "code": "C11_CROSS",
                        "title": "RTOR Cross Traffic",
                        "loc": "leg5_custom",
                        "kind": "veh_cross_traffic",
                        "s_m": 640.0,
                        "params": {"direction": "left_to_right", "speed_mps": 6.0, "trigger_gap_m": 24.0},
                    },
                    {
                        "code": "C12_OCC",
                        "title": "Custom Double-Parked Van + Ped",
                        "loc": "leg5_occ",
                        "kind": "veh_parked_obstacle",
                        "s_m": 1030.0,
                        "params": {"ped_emerge": True, "ped_speed_mps": 1.6},
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    loaded = load_custom_scenarios_json(scen_file)
    assert [x["code"] for x in loaded] == ["C10_PED", "C11_CROSS", "C12_OCC"]

    world = _ScenarioWorld()
    mgr = Route9ScenarioManager(world=world, carla=_fake_carla(), route=_DummyRoute(), scenario_file=scen_file)
    # Also add a 4th custom scenario dynamically via Python API
    mgr.add_scenario({
        "code": "C13_CUTIN",
        "title": "Custom Right-to-Left Cut-in",
        "loc": "leg6_custom",
        "kind": "veh_cutin",
        "s_m": 1280.0,
        "params": {"d_start": 3.4, "d_end": 0.0, "speed_mps": 5.0},
    })

    # Dry-run execution plan is sorted by s_m and includes 9 built-in + 4 custom = 13 scenarios
    plan = mgr.describe_execution_plan()
    assert len(plan) == 13
    assert [p["s_m"] for p in plan] == sorted(p["s_m"] for p in plan)
    assert len(mgr.list_scenarios()) == 13

    # Step through C10_PED (s=340) -> spawns, reports ped_hazard, passes, destroys actor!
    t, dt = 0.0, 0.5
    mgr.step(t, dt, 320.0, 4.0, d_c=0.0, dbg={})
    assert "C10_PED" in mgr._active
    assert len(world.actors) >= 1
    saw_ped_haz = False
    for _ in range(18):
        t += dt
        mgr.step(t, dt, 328.0, 1.0, d_c=0.0, dbg={"brake_src": "ped"})
        _, ph, _ = mgr.has_hazard(328.0)
        saw_ped_haz = saw_ped_haz or ph
    assert saw_ped_haz is True
    mgr.step(t + dt, dt, 365.0, 5.0, d_c=0.0, dbg={})
    assert mgr.summary()["scenarios"]["C10_PED"]["status"] == "PASS"

    # Step through C11_CROSS (s=640) -> spawns, reports lead_hazard, passes, destroys actor!
    t = 40.0
    mgr.step(t, dt, 620.0, 3.0, d_c=0.0, dbg={})
    assert "C11_CROSS" in mgr._active
    lh, _, _ = mgr.has_hazard(620.0)
    assert lh is True
    for _ in range(12):
        t += dt
        mgr.step(t, dt, 622.0, 0.5, d_c=0.0, dbg={"brake_src": "lead"})
    assert mgr.summary()["scenarios"]["C11_CROSS"]["status"] == "PASS"

    # Step through C12_OCC (s=1030) -> spawns 2 actors (van + ped), reports occ_hazard, remove_scenario cleans both!
    t = 70.0
    mgr.step(t, dt, 1010.0, 4.0, d_c=0.0, dbg={})
    assert "C12_OCC" in mgr._active
    assert len(mgr._active["C12_OCC"]["actors"]) == 2
    _, _, oh = mgr.has_hazard(1010.0)
    assert oh is True
    assert mgr.remove_scenario("C12_OCC") is True
    assert "C12_OCC" not in mgr._active

    # Step through C13_CUTIN (s=1280) -> passes cleanly
    t = 90.0
    mgr.step(t, dt, 1264.0, 4.0, d_c=0.0, dbg={})
    assert "C13_CUTIN" in mgr._active
    for _ in range(22):
        t += dt
        mgr.step(t, dt, 1266.0, 2.0, d_c=0.0, dbg={"brake_src": "lead"})
    mgr.step(t + dt, dt, 1340.0, 5.0, d_c=0.0, dbg={})
    sm = mgr.summary()
    assert sm["scenarios"]["C13_CUTIN"]["status"] == "PASS"
    assert sm["custom_passed"] == 3
    assert sm["custom_total"] == 3

    mgr.cleanup()
    assert len(world.actors) == 0, "cleanup() must leave zero stray actors"


def test_stop3_no_passing_car_by_default_and_fast_boarding_within_3s():
    """Stop 3 must NEVER spawn a passing car by default, and both passengers must board within 3.0s dwell (S5 PASS)."""
    world = _ScenarioWorld()
    mgr = Route9ScenarioManager(world=world, carla=_fake_carla(), route=_DummyRoute())
    assert mgr.allow_stop3_pass_car is False

    s3 = mgr.stop_s_map["stop3"]
    t, dt = 0.0, 0.05
    # Approach stop3: waiting passengers spawn on sidewalk and NEVER move before DWELL
    for s_app in (s3 - 30.0, s3 - 15.0, s3 - 4.0):
        mgr.step(t, dt, s_app, 5.0, ego_collision=False, d_c=0.83, stop_state="APPROACH")
        t += dt
    assert mgr.boarding_stats()["stop3"] == {"spawned": 2, "boarded": 0}
    assert mgr.premature_moves == 0
    assert mgr._s5_pass_car is None
    assert not any(a.type_id.startswith("vehicle.") for a in world.actors)

    # Enter realistic stop3 DWELL (d_c=+0.83m matching real Town10HD stop3 lateral offset) for 3.0s
    board_done_t = None
    for tick in range(60):  # 3.00s total at 20 Hz
        mgr.step(t, dt, s3, 0.02, ego_collision=False, d_c=0.83, stop_state="DWELL")
        t += dt
        assert mgr._s5_pass_car is None, "stop3 must NOT spawn _s5_pass_car when allow_stop3_pass_car=False"
        assert not any(a.type_id.startswith("vehicle.") for a in world.actors)
        if board_done_t is None and mgr.boarding_stats()["stop3"]["boarded"] == 2:
            board_done_t = round((tick + 1) * dt, 2)

    assert board_done_t is not None and board_done_t < 3.0, f"stop3 2/2 boarding took {board_done_t}s (must be < 3.0s)"
    assert mgr.boarding_stats()["stop3"] == {"spawned": 2, "boarded": 2}
    assert mgr.pending_boarding(s3) is False
    assert mgr.premature_moves == 0

    # Depart after standard 3.05s dwell -> S5 must PASS cleanly
    stops = [{"id": "stop3", "stop_err_m": 0.19, "stop_gt_lat_m": 0.83, "dwell_s": 3.05, "t_depart": t}]
    mgr.step(t, dt, s3 + 1.0, 1.2, ego_collision=False, stop_records=stops, d_c=0.83, stop_state="DRIVE")
    sm = mgr.summary()
    assert sm["scenarios"]["S5"]["status"] == "PASS", sm["scenarios"]["S5"]
    assert sm["scenarios"]["S5"]["boarded"] == "2/2"

    mgr.cleanup()
    assert len(world.actors) == 0


def test_route9_scenarios_static_security_no_eval_exec_or_tick():
    src = (Path(__file__).resolve().parents[1] / "carla_bridge" / "route9_scenarios.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                assert node.func.id not in ("eval", "exec", "compile")
            elif isinstance(node.func, ast.Attribute):
                assert node.func.attr != "tick"
