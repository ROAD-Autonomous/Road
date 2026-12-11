"""R33 segment runner + raw recorder logic (eval/carla_segment.py, carla_bridge/recorder.py) with stubs; no CARLA."""
import ast, json, math, os, types
import numpy as np
import pytest
from eval import carla_segment as CS
from carla_bridge import recorder as RC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _square(n=100):                                   # closed 4 x 100 m loop, 1 m spacing, point 0 repeated at the end
    e = [(i, 0) for i in range(n)] + [(n, i) for i in range(n)] + [(n - i, n) for i in range(n)] + [(0, n - i) for i in range(n)]
    return np.array(e + [e[0]], float)


def test_segment_window_starts_at_start_s_and_wraps():
    p = _square()
    pts, s0 = CS.segment_window(p, 1, start_s=CS.LEAD_FULL + 390.0, end_s=CS.LEAD_FULL + 450.0)
    assert CS.LEAD_FULL + 389.0 < s0 <= CS.LEAD_FULL + 390.0
    assert pts[0][:2] == pytest.approx((0.0, 10.0), abs=1e-6)          # loop s 390 = 10 m before point 0 on the last side
    q = np.array([x[:2] for x in pts]); L = np.hypot(*np.diff(q, axis=0).T).sum()
    assert L >= 60.0 + CS.MARGIN_M - 1e-6 and pts[12][:2] == pytest.approx((2.0, 0.0), abs=1e-6)   # wrapped past point 0
    assert pts[0][2] == pytest.approx(-90.0)                            # heading -y on that side
    pb, sb = CS.segment_window(p, 1, CS.LEAD_FULL + 390.0, CS.LEAD_FULL + 450.0, back=15.0)
    i = CS.spawn_index(pb, CS.LEAD_FULL + 390.0 - sb)
    assert sb == pytest.approx(s0 - 15.0) and pb[i][:2] == pytest.approx(pts[0][:2])   # spawn = the start_s point


def test_segment_window_matches_the_full_lap_on_route_ppt():
    from carla_bridge import adapter as A
    from eval import carla_route as CR
    xy = CR.load_ppt(os.path.join(ROOT, "carla_bridge", "route_ppt.json"))[0]
    full = A.RouteFrame(CR.loop_points(xy, 1, CS.LEAD_FULL)[0])
    pts, s0 = CS.segment_window(xy, 1, 330.0, 420.0)
    x, y, _ = full.pose(s0)
    assert math.hypot(pts[0][0] - x, pts[0][1] - y) < 0.05 and 329.0 < s0 <= 330.0


def test_jitter_parse_bounds_and_seed():
    assert CS.parse_jitter("0.5,3") == (0.5, 3.0)
    with pytest.raises(ValueError):
        CS.parse_jitter("-1,3")
    a = [CS.jitter(np.random.default_rng(7), 0.5, 3.0) for _ in range(2)]
    assert a[0] == a[1]
    r = np.random.default_rng(1); v = np.array([CS.jitter(r, 0.5, 3.0) for _ in range(500)])
    assert np.abs(v[:, 0]).max() <= 0.5 and np.abs(v[:, 1]).max() <= 3.0 and np.abs(v[:, 0]).max() > 0.45


def test_jittered_pose_left_is_left_in_carla():
    x, y, yaw = CS.jittered_pose(10.0, 5.0, 0.0, 0.5, 3.0)              # facing +x, CARLA y right: left = -y
    assert (x, y) == pytest.approx((10.0, 4.5)) and yaw == pytest.approx(-3.0)
    x, y, _ = CS.jittered_pose(0.0, 0.0, 90.0, 1.0, 0.0)               # facing +y (CARLA "down"): left = +x
    assert (x, y) == pytest.approx((1.0, 0.0), abs=1e-9)


def test_rep_rows_reasons_and_csv(tmp_path):
    base = dict(sim_time_s=20.0, collision=False, collision_actors=[], static_contact=None, aborted=None, stops_done=0)
    ok = CS.rep_row(1, 330, 420, (0.1, -1.0), base, 0.6, True, 421.0)
    assert ok["result"] == "pass" and ok["reason"] == ""
    assert CS.rep_row(2, 330, 420, (0, 0), dict(base, aborted="stuck: v < 0.3"), 0.6, False, 400)["reason"] == "stuck"
    assert CS.rep_row(3, 330, 420, (0, 0), dict(base, collision=True, collision_actors=["vehicle.x"]), 0.6, False, 400)["reason"] == "contact"
    assert CS.rep_row(4, 330, 420, (0, 0), base, 0.6, False, 400)["reason"] == "timeout"
    assert CS.rep_row(5, 330, 420, (0, 0), base, 2.4, True, 421)["reason"].startswith("max |gt_lat|")
    p = str(tmp_path / "seg.csv")
    CS.write_rows(p, [ok]); CS.write_rows(p, [ok])
    lines = open(p).read().splitlines()
    assert lines[0].split(",") == CS.FIELDS and len(lines) == 3


def test_segment_list_from_the_route_data():
    turns, segs = CS.route_segments(os.path.join(ROOT, "carla_bridge", "route_ppt.json"))
    assert [(round(a), round(b), k) for a, b, k, _ in turns] == [(179, 205, "left"), (605, 628, "left")]
    assert segs[0] == ("busstop", 330.0, 420.0) and segs[1] == ("turn1_L", 119.0, 245.0)
    turns9, segs9 = CS.route_segments(os.path.join(ROOT, "carla_bridge", "route9.json"))
    assert len(turns9) == 13 and len(segs9) == 13 and segs9[0] == ("turn1_R", 81.0, 200.0)


class _WP:                                            # stub carla.Waypoint
    def __init__(self, w, right=None, junc=False, nxt=None, lt="Driving"):
        self.lane_width, self._r, self.is_junction, self._n, self.lane_type = w, right, junc, nxt, lt
        self.left_lane_marking = types.SimpleNamespace(type="LaneMarkingType.SolidSolid")
        self.right_lane_marking = types.SimpleNamespace(type="LaneMarkingType.Broken")

    def get_right_lane(self):
        return self._r

    def next(self, d):
        return [self._n] if self._n is not None else []


def test_recorder_label_helpers():
    assert RC.psi_left(90.0, 85.0) == pytest.approx(math.radians(5.0))   # bus yaw smaller = pointing left
    wp = _WP(3.5, right=_WP(3.0, right=_WP(2.0, lt="Sidewalk")))
    assert RC.right_edge_W(wp, "Driving") == (pytest.approx(4.75), 3.5)
    chain = _WP(3.5, nxt=_WP(3.5, nxt=_WP(3.5, junc=True)))
    assert RC.junction_ahead(chain) == (False, 4.0) and RC.junction_ahead(_WP(3.5, junc=True)) == (True, 0.0)
    assert RC.junction_ahead(_WP(3.5)) == (False, None)
    assert RC.mark(wp.left_lane_marking) == "SolidSolid"


def test_recorder_writes_meta_labels_and_images(tmp_path):
    carla = types.SimpleNamespace(Location=lambda x, y, z: (x, y, z), LaneType=types.SimpleNamespace(Driving="Driving"))
    cmap = types.SimpleNamespace(get_waypoint=lambda loc, project_to_road, lane_type: _WP(3.5))
    ego = types.SimpleNamespace(is_at_traffic_light=lambda: False)
    tf = types.SimpleNamespace(location=types.SimpleNamespace(x=0.0, y=0.0, z=0.0), rotation=types.SimpleNamespace(yaw=10.0))
    route = types.SimpleNamespace(pose=lambda s: (0.0, 0.0, 12.0))
    rec = RC.Recorder(str(tmp_path / "run"), 10.0, dict(map="Town10HD_Opt"), 0.05)
    saved = 0
    for k in range(6):
        if rec.due():
            lab = RC.label(carla, cmap, ego, tf, route, 5.0, 335.0, 4.0, 0.2, 0.1, [("stop3", 460.0)], "LANE", None, k * 0.05)
            rec.write(np.zeros((8, 8, 3), np.uint8), np.zeros((8, 8), np.uint8), lab); saved += 1
    rec.close()
    assert saved == 3                                                    # 10 Hz at 20 Hz ticks
    rows = [json.loads(x) for x in open(tmp_path / "run" / "labels.jsonl")]
    assert len(rows) == 3 and set(rows[0]) == set(RC.LABEL_KEYS) and rows[0]["next_stop_m"] == 125.0
    assert rows[0]["psi_rad"] == pytest.approx(math.radians(2.0), abs=1e-4) and rows[0]["W_m"] == 1.75
    assert len(os.listdir(tmp_path / "run" / "rgb")) == 3 and len(os.listdir(tmp_path / "run" / "seg")) == 3
    meta = json.load(open(tmp_path / "run" / "meta.json"))
    assert meta["every_n_ticks"] == 2 and meta["map"] == "Town10HD_Opt"


def test_runtime_never_imports_the_recorder_or_segment_helpers():
    bad = {"carla_bridge.recorder", "eval.carla_segment", "carla"}
    for dp, _, fs in os.walk(os.path.join(ROOT, "road_vision")):
        for fn in fs:
            if fn.endswith(".py"):
                tree = ast.parse(open(os.path.join(dp, fn), encoding="utf-8").read())
                for n in ast.walk(tree):
                    names = [a.name for a in n.names] if isinstance(n, ast.Import) else (
                        [n.module or ""] if isinstance(n, ast.ImportFrom) else [])
                    assert not any(x in bad or x.startswith("carla.") for x in names), (fn, names)


def test_carla_run_has_the_segment_cli():
    src = open(os.path.join(ROOT, "eval", "carla_run.py"), encoding="utf-8").read()
    for flag in ("--start_s", "--end_s", "--reps", "--jitter", "--record", "--rec_hz"):
        assert f'"{flag}"' in src
    assert "def run_segments(" in src and "seg=seg" in src


def test_segment_rep_and_recorder_on_fake_carla(monkeypatch, tmp_path):
    """End-to-end on tests/fake_carla.py: a route9 segment with jitter and the raw recorder on (no CARLA)."""
    from tests import fake_carla
    from eval import carla_route as CR, carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    sc = dict(R.route9(), v0=0.0)
    client = fake_carla.Client(); world = client.get_world()
    seg = dict(start_s=200.0, end_s=260.0, jit=(0.3, -2.0))
    r = R.run_row(client, world, fake_carla, sc, dump_root=str(tmp_path), seg=seg, record=dict(dir=str(tmp_path / "rec"), hz=10.0))
    assert "error" not in r, r
    sg = r["segment"]
    assert 199.0 < sg["s0"] + CS.BACK_M <= 200.0 and sg["jit"] == (0.3, -2.0)
    row = CS.rep_row(1, 200.0, 260.0, seg["jit"], r, sg["max_abs_gt_lat_m"] or 0.0, sg["reached_end"], sg["s_reached"])
    assert row["result"] in ("pass", "fail") and set(row) == set(CS.FIELDS)
    runs = os.listdir(tmp_path / "rec")
    assert len(runs) == 1 and runs[0].startswith("route9_") and runs[0].endswith("_s200")
    lab = [json.loads(x) for x in open(tmp_path / "rec" / runs[0] / "labels.jsonl")]
    assert lab and all(195.0 < x["route_s"] < 275.0 for x in lab)
