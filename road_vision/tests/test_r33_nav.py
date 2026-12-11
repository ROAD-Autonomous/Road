"""R33-C nav_hints=False: route-label command queue, desync guard, vision hint in the planner, and no map / waypoint /
route-geometry use on the drive path (offline, no CARLA)."""
import ast, os
import numpy as np
import pytest
from road_vision.nav import route_label as RL, commands as NQ

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R9 = RL.load(os.path.join(ROOT, "routes", "route9.yaml"))


def _drive(q, det_s, end, ds=0.5):
    """Odometry from the queue's anchor to `end`; a detection (rise) at each s in det_s. -> list of (s, kind) taken."""
    out, s, det = [], q.s(0.0), sorted(det_s)
    odo = 0.0
    while s < end:
        rise = bool(det) and s >= det[0]
        if rise:
            det.pop(0)
        turn, lc, dbg = q.step(odo, rise)
        if dbg["nh_ev"] == "take":
            out.append((round(s), turn["kind"]))
        odo += ds; s = q.s(odo)
    return out


def _mid(j):
    return 0.5 * (j["s_in_m"] + j["s_out_m"])


def test_all_detected_takes_every_command_in_order():
    q = NQ.CommandQueue(R9); q.anchor(-50.0, 0.0, leg=0)
    js = [j for g in R9["legs"] for j in g["junctions"]]
    got = _drive(q, [j["s_in_m"] - 4.0 for j in js], 1810.0)
    assert [k for _, k in got] == [NQ.KIND[j["cmd"]] for j in js] and not q.missed and q.ignored == 0


def test_missed_and_false_detections_do_not_shift_later_commands():
    q = NQ.CommandQueue(R9); q.anchor(-50.0, 0.0, leg=0)
    leg = R9["legs"][2]["junctions"]                         # L R L between stop3 and stop4
    det = [leg[0]["s_in_m"] - 4.0, 400.0, leg[2]["s_in_m"] - 4.0]   # miss the R, a false detection at s 400
    got = _drive(q, [R9["legs"][0]["junctions"][0]["s_in_m"], R9["legs"][1]["junctions"][0]["s_in_m"]] + det, 460.0)
    assert [k for _, k in got] == ["right", "right", "left", "left"]   # 3rd L still gets its own L, not the missed R
    assert len(q.missed) == 1 and q.ignored == 1


def test_detection_before_the_window_is_ignored_and_the_command_waits():
    q = NQ.CommandQueue(R9); q.anchor(0.0, 0.0, leg=0)
    j = R9["legs"][0]["junctions"][0]
    got = _drive(q, [j["s_in_m"] - NQ.WIN_PRE - 10.0, j["s_in_m"]], 118.0)
    assert got == [(j["s_in_m"], "right")] and q.ignored == 1


def test_stop_anchor_drops_the_earlier_leg_and_resets_drift():
    q = NQ.CommandQueue(R9); q.anchor(-50.0, 0.0, leg=0)
    q.step(30.0, False)
    q.anchor(R9["stops"][2]["s_m"], 500.0, leg=3)            # stop4 done (odometry had drifted: odo 500 at s 455)
    assert q.cmds[q.ptr]["leg"] == 3 and q.s(510.0) == R9["stops"][2]["s_m"] + 10.0
    assert len(q.missed) == 5                                # legs 0-2: R, R, L, R, L never detected


def test_turn_and_lane_change_hints():
    q = NQ.CommandQueue(R9); q.anchor(240.0, 0.0, leg=2)
    turn, lc, _ = q.step(0.0, False)
    assert turn is None and lc == dict(kind="left", d_m=40.0)   # label lane change at s 280
    q.step(15.0, True)                                       # detection at s 255: the R of 255-280
    t2, _, d = q.step(20.0, False)
    assert t2 == dict(kind="right", d_m=NQ.D_TURN - 5.0) and d["nh_next"] == "L"


def test_planner_vision_hint_uses_the_detector_and_the_queue():
    from road_vision import config as C
    from road_vision.control.planner import Controller
    ctl = Controller(8.0, [])
    q = NQ.CommandQueue(R9); q.anchor(80.0, 0.0, leg=0); ctl.nav = q; ctl.dbg_r25 = {}
    C.OPTS["nav_hints"] = False
    try:
        hints = [ctl._vision_hint(5.0, {"fs_dr10": 9.0}, 1.0) for _ in range(25)]
    finally:
        C.OPTS["nav_hints"] = True
    assert hints[18] == (None, None) and hints[19][0] == dict(kind="right", d_m=NQ.D_TURN)
    assert ctl.dbg_r25["nh_i"] == 1 and ctl.dbg_r25["nh_on"] == 1


def _names(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            yield n.module or ""


def test_drive_path_source_never_touches_carla_map_or_route_geometry():
    for dp, _, fs in os.walk(os.path.join(ROOT, "road_vision")):
        for fn in fs:
            if fn.endswith(".py"):
                src = open(os.path.join(dp, fn), encoding="utf-8").read()
                names = list(_names(ast.parse(src)))
                assert not any(x == "carla" or x.startswith(("carla.", "carla_bridge", "eval")) for x in names), (fn, names)
                attrs = {n.attr for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute)}
                assert not attrs & {"get_waypoint", "get_map", "route_turns", "route_lane_changes", "TurnHints"}, fn


def test_nav_hints_false_run_uses_no_map_or_route_hints_after_handover(monkeypatch, tmp_path):
    """fake CARLA route9 row with nav_hints=False: the route-geometry hint builders raise if called, and the map's
    get_waypoint raises once the controller has started driving (the harness may use it before, for the spawn)."""
    from tests import fake_carla
    from eval import carla_route as CR, carla_run as R
    from road_vision.control import planner as P
    xs = np.arange(100.0, 2200.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))

    def boom(*a, **k):
        raise AssertionError("route geometry / map used on the drive path")
    for name in ("route_turns", "route_lane_changes", "lc_nav_hints", "TurnHints"):
        monkeypatch.setattr(CR, name, boom)
    driving = {"on": False}
    real_step = P.Controller.step

    def step(self, *a, **k):
        driving["on"] = True
        return real_step(self, *a, **k)
    monkeypatch.setattr(P.Controller, "step", step)
    real_wp = fake_carla.Map.get_waypoint

    def wp(self, *a, **k):
        if driving["on"]:
            boom()
        return real_wp(self, *a, **k)
    monkeypatch.setattr(fake_carla.Map, "get_waypoint", wp)
    sc = dict(R.route9(), max_t=25.0)
    client = fake_carla.Client(); world = client.get_world()
    logs = []
    r = R.run_row(client, world, fake_carla, sc, log=logs.append, dump_root=str(tmp_path), dump_n=5,
                  opt_overrides=[("nav_hints", False), ("junction", True), ("lane_change", True)])
    assert "error" not in r and driving["on"]
    assert r["nav"]["label"] == "route9" and any("nav_hints=False" in x for x in logs)
    assert r["stop_detector"].startswith("cv_shelter")
