"""Unit tests for integrated Route9ScenarioManager with boarding and strict GT scoring (no CARLA needed)."""
from carla_bridge.route9_scenarios import Route9ScenarioManager, SCENARIO_META


class _DummyRoute:
    def pose(self, s_m, d_m=0.0):
        return float(s_m), float(d_m), 0.0


def test_route9_scenario_manager_strict_boarding_and_scoring():
    mgr = Route9ScenarioManager(world=None, carla=None, route=_DummyRoute())
    stops = [
        {"id": "stop2", "stop_err_m": 0.9, "stop_gt_lat_m": 0.1, "dwell_s": 3.05, "t_depart": 20.0},
        {"id": "stop3", "stop_err_m": -0.7, "stop_gt_lat_m": 0.2, "dwell_s": 3.05, "t_depart": 35.0},
        {"id": "stop6", "stop_err_m": 0.4, "stop_gt_lat_m": 0.1, "dwell_s": 3.05, "t_depart": 120.0},
    ]
    t = 0.0
    s_c = 100.0
    dt = 0.5
    while s_c < 1880.0:
        # Yield cleanly in advance of hazard zones and board all waiting passengers at stops
        if any(abs(s_c - sv) <= 4.0 for sv in mgr.stop_s_map.values()):
            for _ in range(10):
                mgr.step(t, dt, s_c, 0.1, ego_collision=False, stop_records=stops, d_c=0.0, stop_state="DWELL")
                t += dt
            s_c += 5.0
            continue
        # Trigger S1 (ped at 478), S2 (ped at 1470), S3 (ped at 1605) while staying >= 8m upstream (min_dist >= 3.5m)
        if any(abs(s_c - hs) <= 3.0 for hs in (463.0, 1455.0, 1590.0)):
            for _ in range(14):
                mgr.step(t, dt, s_c, 1.0, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "ped"})
                t += dt
            s_c += 25.0
            continue
        # Trigger S7 (756..798), S8 (900..985), S9 (1815..1855) while staying behind vehicle (min_gap >= 5m)
        if 756.0 <= s_c <= 766.0:
            for _ in range(32):
                mgr.step(t, dt, s_c, 3.0, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "lead"})
                t += dt
            s_c += 40.0
            continue
        if 895.0 <= s_c <= 905.0 or 1795.0 <= s_c <= 1805.0:
            for _ in range(26):
                mgr.step(t, dt, s_c, 3.0, ego_collision=False, stop_records=stops, d_c=0.0, dbg={"brake_src": "lead"})
                t += dt
            s_c += 65.0
            continue
        mgr.step(t, dt, s_c, 6.5, ego_collision=False, stop_records=stops, d_c=0.0, dbg={})
        t += dt
        s_c += 5.0

    sm = mgr.summary()
    assert sm["total"] == len(SCENARIO_META) == 9
    assert sm["boarding"]["spawned"] > 0
    assert sm["boarding"]["boarded"] == sm["boarding"]["spawned"]
    assert sm["passed"] == 9
    for code, _, _ in SCENARIO_META:
        assert sm["scenarios"][code]["status"] == "PASS"
