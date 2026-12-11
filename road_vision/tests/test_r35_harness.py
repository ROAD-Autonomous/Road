"""R35 item 1: segment harness fixes (launch-artefact contact, per-state |gt_lat| gate, segment frames.csv) and the
re-score of the CARLA R32 segment logs (reports/carla_laptop/r32/data, Elon 2026-11-30)."""
import csv, os
import numpy as np
from carla_bridge import adapter as A
from eval import carla_segment as CS, rescore_segments as RS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R32 = os.path.join(ROOT, "reports", "carla_laptop", "r32", "data")


def _launch(sc, t_move):
    """Standing start: throttle 1.0 at v 0 until t_move, then accelerate 1 m/s^2."""
    v, t = 0.0, 0.0
    while t < 6.0:
        v = 0.0 if t < t_move else v + 0.05
        sc.step(t, v, 0.0, 1.0, 0.05)
        t += 0.05
    return v


def test_standing_start_blocked_is_flagged_not_counted():
    s = A.StaticContact()
    _launch(s, 2.3)                                            # R32: 'blocked' at t 2.0-2.25 s, then the bus drives off
    assert [k for _, k in s.events] == ["blocked"] and s.counted() == []
    assert s.report()[0]["ignored"] == "launch"


def test_blocked_after_launch_still_counts():
    s = A.StaticContact()
    _launch(s, 0.5)
    for k in range(60):                                        # pinned on a curb: throttle 1.0 at v 0.02 for 3 s
        s.step(6.0 + k * 0.05, 0.02, 0.0, 1.0, 0.05)
    assert s.counted() and s.counted()[-1][1] == "blocked" and "ignored" not in s.report()[-1]


def test_never_launched_bus_is_not_contact_but_stuck_abort_still_fails():
    s = A.StaticContact()
    for k in range(120):
        s.step(k * 0.05, 0.0, 0.0, 1.0, 0.05)
    assert s.events and s.counted() == []                      # v never reached 1 m/s -> launch artefact
    r = dict(static_contact=s.report(), collision=True, aborted="stuck: 4 s")
    row = CS.rep_row(1, 0, 10, (0, 0), r, 0.2, False, 3.0)
    assert row["result"] == "fail" and row["reason"] == "stuck" and row["contact"] == 0


def test_per_state_gate():
    r = dict(static_contact=[], collision=False)
    ok = CS.rep_row(1, 119, 245, (0, 0), r, 2.6, True, 245, by_state={"LANE": 1.2, "HOLD": 2.6, "TURN": 2.1})
    assert ok["result"] == "pass" and ok["max_lat_HOLD"] == 2.6 and ok["max_lat_REACQ"] == ""
    bad = CS.rep_row(1, 119, 245, (0, 0), r, 2.6, True, 245, by_state={"LANE": 1.9, "TURN": 2.6})
    assert bad["result"] == "fail" and bad["reason"].startswith("max |gt_lat| LANE 1.90 > 1.75")
    old = CS.rep_row(1, 119, 245, (0, 0), r, 1.8, True, 245)   # pre-R35 run: single gate
    assert old["result"] == "fail" and set(old) == set(CS.FIELDS)


def test_launch_contact_rescored_from_r32_logs():
    rows = RS.score(RS.load(os.path.join(R32, "s2", "chain32_s2.txt")), gate=2.5)
    f31 = [r for r in rows if not r["group"].endswith("NH")]
    assert len(f31) == 10 and all(r["contact"] == 0 for r in f31)               # harness said 9/10 contact
    assert all(r["contact_ignored"].startswith("blocked@2.") for r in f31 if r["contact_ignored"])
    s = RS.summary(rows)
    assert s["119-245#0"]["passed"] == 6 and s["119-245#1 NH"]["passed"] == 0


def test_r32_corrected_counts():
    want = {("s1", "carla_20261130_014927.json", 1.75): {"330-420#0": 9},
            ("s1", "carla_20261130_014927.json", 2.5): {"330-420#0": 10},
            ("s3", "chain32_s3.txt", 1.75): {"545-668#0": 2, "545-668#1 NH": 4},
            ("s3", "chain32_s3.txt", 2.5): {"545-668#0": 4, "545-668#1 NH": 10}}
    for (d, f, g), exp in want.items():
        got = {k: v["passed"] for k, v in RS.summary(RS.score(RS.load(os.path.join(R32, d, f)), gate=g)).items()}
        assert got == exp, (f, g, got)


def test_segment_on_fake_carla_writes_frames_csv(monkeypatch, tmp_path):
    from tests import fake_carla
    from eval import carla_route as CR, carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    sc = dict(R.route9(), v0=0.0)
    client = fake_carla.Client(); world = client.get_world()
    r = R.run_row(client, world, fake_carla, sc, dump_root=str(tmp_path), seg=dict(start_s=200.0, end_s=260.0, jit=(0.3, -2.0)))
    assert "error" not in r, r
    d = r["dump"]
    assert d and os.path.basename(d).startswith("route9_s200_260_".replace("route9", "dump_route9"))
    rows = list(csv.DictReader(open(os.path.join(d, "frames.csv"))))
    assert rows and {"route_s", "jn_state", "lf_e", "est_fit", "v_src", "junction"} <= set(rows[0])
    s = [float(x["route_s"]) for x in rows]
    assert 199.0 < s[0] < 212.0 and all(x["jn_state"] for x in rows)
    assert not [f for f in os.listdir(d) if f.endswith(".png")]            # no --dump: frames.csv only
    by = r["segment"]["max_lat_by_state"]
    assert by and abs(max(by.values()) - r["segment"]["max_abs_gt_lat_m"]) < 1e-3
    row = CS.rescore(r, rep=1)
    assert row["dump"] == d and set(row) == set(CS.FIELDS)
