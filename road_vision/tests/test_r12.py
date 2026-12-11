"""R12: curve-exit swing on the real CARLA R11 lane_only run (reports/carla_laptop/r11_lane_only/frames.csv) and the
LaneMemory fix, compared in the kinematic replay. CARLA itself is not run here (CARLA 미검증)."""
import json, os
import numpy as np
import pytest
from road_vision import config as C
from road_vision.control.pure_pursuit import LaneMemory
from eval import kin_replay as KR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "reports", "carla_laptop", "r11_lane_only")
F = 7.751                                                     # cam_fwd_m in the R11 result JSON

def mem_fn():
    m, st = LaneMemory(), {"d": 0.0}
    def fn(fit, v):
        m.update(fit, v, st["d"], C.DT); st["d"] = m.steer(fit, v); return st["d"]
    return fn

def test_r11_run_facts():
    j = json.load(open(os.path.join(RUN, "carla_20261123_223820.json"), encoding="utf-8"))["results"][0]
    assert j["cam_fwd_m"] == F and j["lane_departures"] == 54 and j["route_complete"] and j["unnecessary_brakes"] == 0
    c = json.load(open(os.path.join(RUN, "calib.json"), encoding="utf-8"))
    assert c["brk_map"]["status"] == "PASS" and c["brk_map"]["value"][-1] == [1.0, 14.018]

def test_curvature_estimates_agree_and_exit_unwinds_on_arc():
    P, vf, sot, lead, kg, kk, t = KR.carla_segment(os.path.join(RUN, "frames.csv"), F)
    m = (t > 8) & (t < 38)
    assert np.corrcoef(kg[m], kk[m])[0, 1] > 0.95            # geometric and kinematic curvature agree
    arc = (t >= 12) & (t <= 24)
    assert 30 < 1 / abs(0.5 * (kg[arc] + kk[arc]).mean()) < 50   # right curve R ~ 42 m
    i = int(np.argmin(np.abs(t - 25.5)))
    k_path = 0.5 * (kg[i] + kk[i])
    assert k_path < -0.02                                     # rear axle still on the arc at 25.5 s ...

def _seg(fn):
    P, vf, sot, lead, *_ = KR.carla_segment(os.path.join(RUN, "frames.csv"), F)
    o = KR.simulate(P=P, v_fn=vf, cam_fwd=F, cam_fwd_ctl=F, steer_fn=fn, L=C.WHEELBASE)
    s24 = sot(24.0); e, q = o[:, 1], o[:, 5]
    return e[(q > lead) & (q < s24)].min(), e[q >= s24].max()

def test_replay_reproduces_carla_and_lane_memory_fixes_it():
    ent, ex = _seg(None)                                      # plain pure pursuit, ideal perception
    assert -0.65 < ent < -0.35 and 0.75 < ex < 1.0           # CARLA: -0.428 / +0.915
    ent2, ex2 = _seg(mem_fn())
    assert ex2 < 0.5 and ent2 > ent

@pytest.mark.parametrize("R,v,tau", [(30, 3, 0.0), (30, 3, 0.5), (40, 3, 0.0), (40, 3, 0.5), (60, 6, 0.0), (60, 6, 0.5)])
def test_lane_memory_no_worse_than_pp_on_curves(R, v, tau):
    a = KR.simulate(R=R, v=v, cam_fwd=F, cam_fwd_ctl=F, tau=tau, L=C.WHEELBASE)
    b = KR.simulate(R=R, v=v, cam_fwd=F, cam_fwd_ctl=F, tau=tau, steer_fn=mem_fn(), L=C.WHEELBASE)
    assert b[:, 1].min() >= a[:, 1].min() and b[:, 1].max() <= a[:, 1].max()      # entry and exit both not worse

def test_glitch_guard():
    m = LaneMemory()
    good, bad = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.4])
    for _ in range(40):
        m.update(good, 5.0, 0.0, C.DT)
    n = len(m.pts)
    for _ in range(10):
        m.update(bad, 5.0, 0.0, C.DT)
    assert m.rej == 10 and all(abs(m._to_veh(p)[1]) < 1e-6 for p in m.pts)

def test_lane_mem_is_carla_ab_row_only():
    from eval import carla_run as R
    from carla_bridge import config as K
    rows = {s["name"]: s for s in R.scenario_table(extra=True)}
    assert rows["lane_only_mem"]["opts"]["lane_mem"] is True and not rows["lane_only"].get("opts", {}).get("lane_mem")
    assert "lane_mem" not in K.CARLA_OPTS and C.OPTS_DEFAULT["lane_mem"] is False
    assert all(not s.get("opts", {}).get("lane_mem") for n, s in rows.items()
               if n not in ("lane_only_mem", "route_ppt", "route_ppt_noridge", "route9"))   # R13/R14: route rows ask for lane_mem ON
