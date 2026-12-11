"""R13 route_ppt + StopManager (CARLA 미검증: fake_carla only)."""
import math, os, csv
import numpy as np
import pytest
from tests import fake_carla
from eval import carla_route as CR
from carla_bridge import adapter as A

def test_route_file_matches_source_and_order():
    pts, stops, dwell = CR.load_ppt()
    assert len(pts) == 639 and dwell == 15.0 and np.hypot(*(pts[0] - pts[-1])) < 0.5
    seg = np.hypot(*np.diff(pts, axis=0).T)
    assert seg.max() < 1.05 and abs(seg.sum() - 638.0) < 1.0
    s = np.r_[0, np.cumsum(seg)]
    idx = [int(np.argmin(np.hypot(*(pts - np.array(stops[k]["position"])).T))) for k in ("stop1", "stop2", "stop3", "stop4")]
    assert idx == sorted(idx) and idx[0] == 0                       # BusStop5 -> 2 -> 3 -> 4 along the point order
    assert [stops[k]["asset"][:12] for k in ("stop1", "stop2")] == ["BP_BusStop5_", "SM_BusStop2_"]

class FlipMap:
    """Lanes exactly on the route with CARLA y = -source y; yaw = route heading."""
    def __init__(self, pts):
        q = np.c_[pts[:, 0], -pts[:, 1]]; self.q = q
        d = np.diff(np.r_[q, q[-1:] + (q[-1:] - q[-2:-1])], axis=0); self.yaw = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    def get_waypoint(self, loc, project_to_road=True, lane_type=None):
        i = int(np.argmin(np.hypot(self.q[:, 0] - loc.x, self.q[:, 1] - loc.y)))
        return fake_carla.types.SimpleNamespace(transform=fake_carla.Transform(fake_carla.Location(*self.q[i], 0.0), fake_carla.Rotation(yaw=self.yaw[i])))

def test_y_sign_direction_and_loop():
    pts, stops, _ = CR.load_ppt()
    m = FlipMap(pts)
    sgn, err = CR.choose_y_sign(m, fake_carla, pts)
    assert sgn == -1 and err[-1] < 0.01 and err[1] > 2.0
    route_pts, n_lead = CR.loop_points(pts, sgn, 53.0)
    assert CR.check_direction(m, fake_carla, route_pts) < 5.0
    r = A.RouteFrame(route_pts)
    assert 53.0 <= r.s[n_lead] < 55.0 and abs(r.length - r.s[n_lead] - 638.0) < 1.5
    rev = [(x, y, (yaw + 180.0) % 360.0) for x, y, yaw in route_pts]
    with pytest.raises(RuntimeError):
        CR.check_direction(m, fake_carla, rev)                       # driving against the lanes is refused
    ss = dict(CR.stop_route_s(r, stops, sgn, n_lead))
    assert [k for k, _ in CR.stop_route_s(r, stops, sgn, n_lead)] == CR.STOP_ORDER
    assert ss["stop2"] == pytest.approx(r.s[n_lead] + 206.0, abs=1.5) and ss["stop1"] == r.length

class BiasDet(CR.ShelterDetector):
    name = "test"
    def __init__(self, truth): self.truth = truth
    def detect(self, bgr):
        d = self.truth()
        return dict(dist_m=d, conf=1.0, box=None) if 5.0 < d < 30.0 else None

def drive(sm, s_true0, v0=8.0, hint_bias=0.0, t_max=200.0, dt=0.05):
    s, v, t = s_true0, v0, 0.0
    sm.s_est += hint_bias                                            # odometry / map error of the nav hint
    stops = []
    while t < t_max and not sm.done:
        a = sm.step(np.zeros((2, 2, 3), np.uint8), v, dt, t)
        a = 0.5 * (8.0 - v) if a is None else min(a, 0.5 * (8.0 - v))
        s += v * dt; v = max(0.0, v + a * dt); t += dt            # same order as the manager's odometry
        if sm.cur and "t_stop" in sm.cur and "stop_err_m" not in sm.cur:
            sm.cur["stop_err_m"] = round(s - dict(sm.stops)[sm.cur["id"]], 2); stops.append(sm.cur["stop_err_m"])
    return sm, stops, t

def test_stop_fallback_stops_at_hint_and_dwells():
    sm = CR.StopManager([("stop2", 100.0), ("stop3", 200.0)], 0.0, 3.0)
    sm, errs, t = drive(sm, 0.0, hint_bias=2.0)                      # hint 2 m optimistic -> stops 2 m early
    assert sm.done and len(sm.records) == 2
    assert all(r["vision"] is False and r["dwell_s"] >= 3.0 for r in sm.records)
    assert all(e == pytest.approx(-2.0, abs=0.15) for e in errs)

def test_stop_vision_overrides_hint():
    box = {}
    sm = CR.StopManager([("stop2", 100.0)], 0.0, 1.0)
    sm.det = BiasDet(lambda: 100.0 - box["s"])
    s, v, t = 0.0, 8.0, 0.0
    sm.s_est += 4.0                                                  # hint 4 m wrong, vision exact
    while not sm.done and t < 100:
        box["s"] = s
        a = sm.step(None if False else np.zeros((2, 2, 3), np.uint8), v, 0.05, t)
        a = 0.5 * (8.0 - v) if a is None else min(a, 0.5 * (8.0 - v))
        s += v * 0.05; v = max(0.0, v + a * 0.05); t += 0.05
        if sm.cur and "t_stop" in sm.cur and "err" not in box:
            box["err"] = s - 100.0
    assert sm.records[0]["vision"] is True and abs(box["err"]) < 0.5

def test_route_ppt_row_runs_on_fake_carla(monkeypatch, tmp_path):
    from eval import carla_run as R
    xs = np.arange(100.0, 400.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {k: dict(id=k, asset=k, position=[x, 0.0]) for k, x in (("stop1", 100.0), ("stop2", 150.0), ("stop3", 200.0), ("stop4", 250.0))}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    sc = R.route_ppt()
    assert sc["opts"]["lane_mem"] is True and sc["ppt"]
    sc["max_t"] = 30.0
    from road_vision.control import planner as P                     # R16: the fake camera shows no lane, and a stop
    monkeypatch.setattr(P.Controller, "stop_lane_ok", lambda self: True)   # needs a validated lane (Planner.stop_lane_ok)
    client = fake_carla.Client(); world = client.get_world()
    r = R.run_row(client, world, fake_carla, sc, dump_root=str(tmp_path))
    assert r["scenario"] == "route_ppt" and r["stops_total"] == 4 and r["stop_detector"].startswith("none")
    assert r["stops_done"] >= 1 and r["stops"][0]["vision"] is False and "stop_err_m" in r["stops"][0]
    rows = list(csv.DictReader(open(os.path.join(r["stops_dump"], "stops_frames.csv"), encoding="utf-8")))
    assert rows and all(os.path.exists(os.path.join(r["stops_dump"], x["file"])) for x in rows)
    assert all(-2.5 < float(x["gt_dist_m"]) < 61.0 for x in rows)


def test_stop_manager_ackermann_front_speed():
    sm_str = CR.StopManager([("stop1", 200.0)], 0.0, 3.0, wheelbase=6.0, l_cam=7.75, l_cg=2.615)
    sm_trn = CR.StopManager([("stop1", 200.0)], 0.0, 3.0, wheelbase=6.0, l_cam=7.75, l_cg=2.615)
    sm_str.step(None, 5.0, 1.0, 1.0, steer=0.0)
    sm_trn.step(None, 5.0, 1.0, 1.0, steer=0.35)
    assert abs(sm_str.s_est - 5.0) < 1e-6
    assert sm_trn.s_est > sm_str.s_est + 0.3
