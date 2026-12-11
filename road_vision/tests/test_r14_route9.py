"""R14 route9: the 9-stop Town10 loop (road_bus_app/config.json) as a CARLA row (CARLA 미검증: fake_carla only)."""
import csv, hashlib, json, math, os
import numpy as np
import pytest
from tests import fake_carla
from eval import carla_route as CR
from carla_bridge import adapter as A

SRC = "/workspace/road_bus_app/config.json"


def test_route9_file():
    d = json.load(open(CR.ROUTE9_PATH, encoding="utf-8"))
    pts, stops, dwell = CR.load_ppt(CR.ROUTE9_PATH)
    assert len(pts) == 1815 and dwell == 15.0 and np.hypot(*(pts[0] - pts[-1])) < 0.5
    seg = np.hypot(*np.diff(pts, axis=0).T)
    assert seg.max() < 1.05 and abs(seg.sum() - 1813.6) < 1.0
    assert CR.stop_order(CR.ROUTE9_PATH) == [f"stop{i}" for i in range(2, 10)] + ["stop1"]
    assert d["source_sha256"] == "f75964d1bf3a47ee909ecdf44fbc3aa9965892a32c46d047d2f969ffd3176134"
    if os.path.exists(SRC):                                          # box only: the copy matches its source
        raw = open(SRC, "rb").read(); src = json.loads(raw)
        assert hashlib.sha256(raw).hexdigest() == d["source_sha256"] and src["route"]["points"] == d["points"]
    assert CR.stop_order() == CR.STOP_ORDER                          # route_ppt.json has no stop_order: unchanged


def test_route9_stops_in_order_and_turn_hints():
    pts, stops, _ = CR.load_ppt(CR.ROUTE9_PATH)
    rp, n_lead = CR.loop_points(pts, 1, 53.0)
    r = A.RouteFrame(rp)
    ss = CR.stop_route_s(r, stops, 1, n_lead, CR.stop_order(CR.ROUTE9_PATH))
    s = [v - r.s[n_lead] for _, v in ss]
    assert s == sorted(s) and s[0] == pytest.approx(120.0, abs=2) and s[-1] == pytest.approx(1813.6, abs=1.5)
    for sid, v in ss[:-1]:                                           # every stop lies on the route (<= 2 m)
        x, y = stops[sid]["position"]
        i = int(np.searchsorted(r.s, v))
        assert np.hypot(r.x[i] - x, r.y[i] - y) < 2.1
    turns = CR.route_turns(r)
    assert len(turns) == 13 and sum(k == "left" for *_, k, _ in turns) == 6
    assert any(abs(a - n_lead - 617) < 3 and 85 < d < 95 for a, _, _, d in turns)   # R16: the s 606-614 swing is a lane
    #   jog (heading -90 -> -139 -> -93 deg, 3.2 m right), no longer part of the turn (R14 merged it, R15 angle 90.0)
    lcs = CR.route_lane_changes(r, turns)
    assert any(abs(a - n_lead - 607) < 3 and k == "right" for a, _, k, _ in lcs)
    assert any(abs(a - n_lead - 648) < 3 and k == "left" for a, _, k, _ in lcs)   # between turns 606 and 668 (R15 missed)


def test_stop_projection_takes_the_first_pass():
    """A loop that passes the stop twice: the earlier pass (after the previous stop) wins, not the closer later one."""
    xs = np.arange(0.0, 300.0, 1.0)
    pts = [(x, 0.0, 0.0) for x in xs] + [(299.0 - x, 0.3, 180.0) for x in xs]
    r = A.RouteFrame(pts)
    stops = {"a": dict(position=[100.0, 0.2]), "b": dict(position=[250.0, 0.0]), "z": dict(position=[0.0, 0.0])}
    ss = dict(CR.stop_route_s(r, stops, 1, 0, ["a", "b", "z"]))
    assert ss["a"] == pytest.approx(100.0, abs=1.0) and ss["b"] == pytest.approx(250.0, abs=1.0)


def test_route9_row_runs_on_fake_carla(monkeypatch, tmp_path):
    from eval import carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    seen = {}
    def fake_load(path=None):
        seen["path"] = path
        return pts, stops, 1.0
    monkeypatch.setattr(CR, "load_ppt", fake_load)
    sc = R.route9()
    assert sc["route_file"] == "route9.json" and sc["opts"]["lane_mem"] is True and sc["ppt"]
    sc["max_t"] = 40.0
    client = fake_carla.Client(); world = client.get_world()
    r = R.run_row(client, world, fake_carla, sc, dump_root=str(tmp_path))
    assert seen["path"].endswith("route9.json")
    assert r["scenario"] == "route9" and r["stops_total"] == 9 and r["stops_done"] >= 1
    assert list(r["stop_route_s"]) == [f"stop{i}" for i in range(2, 10)] + ["stop1"]
    assert os.path.basename(r["stops_dump"]).startswith("stops_route9_")


def test_route9_replay_smoke():
    """R14 diagnostic replay (kinematic, not CARLA): runs the real route9 geometry, reports per-turn errors."""
    from eval import route9_replay as RR
    r = RR.run("lost", True, cam_fwd=7.751, zone=(15.0, 8.0))
    assert len(r["turns"]) == 13 and r["turns_passed"] >= 1 and r["turns"][0]["max_in"] < 3.0
    P = np.c_[np.arange(0, 50, 0.1), np.zeros(500), np.zeros(500)]
    assert RR.camera_fit(P, 0.0, 0.0, 0.0, 0) is not None                 # straight road ahead: seen
    assert RR.camera_fit(P, 0.0, 0.0, math.pi / 2, 0) is None             # road crossing at 90 deg: not this lane
