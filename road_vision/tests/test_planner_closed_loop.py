"""Closed-loop behaviour of control/planner.py on three synthetic scenarios (noise OFF, base seed, defaults unchanged):
jaywalker yield (s1), occluded pedestrian behind a parked van (s3), precise bus-stop stop (s4). Asserts the PASS rule
(no collision, no unneeded brake, no lane departure, route complete, ped >= 2 m, stop error <= 0.5 m), not exact values.
Runs the three scenarios in parallel (~35 s)."""
from multiprocessing import get_context

def _run(name):
    from sim import scenarios as S
    from eval.evaluator import run
    r = run(getattr(S, name)(False))
    return name, {k: r.get(k) for k in ("collision", "unnecessary_brakes", "lane_departures", "route_complete", "ped_min_dist_m", "stop_err_m")}

def test_planner_pass_rule_on_core_scenarios():
    with get_context("spawn").Pool(3) as p:
        res = dict(p.map(_run, ["s1_jaywalk", "s3_occluded", "s4_normal_stop"]))
    for name, r in res.items():
        assert not r["collision"] and r["unnecessary_brakes"] == 0 and r["lane_departures"] == 0 and r["route_complete"], (name, r)
    assert res["s1_jaywalk"]["ped_min_dist_m"] >= 2.0 and res["s3_occluded"]["ped_min_dist_m"] >= 2.0
    assert abs(res["s4_normal_stop"]["stop_err_m"]) <= 0.5
