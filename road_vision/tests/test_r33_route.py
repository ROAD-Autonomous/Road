"""R33-B route labels routes/<route>.yaml: parse, structure, and agreement with the route data (offline)."""
import os
import pytest
from road_vision.nav import route_label as RL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XODR = "/workspace/road_bus_app/tools/Town10HD.xodr"


@pytest.mark.parametrize("name", ["route_ppt", "route9"])
def test_label_agrees_with_the_route_data(name):
    from carla_bridge import adapter as A
    from eval import carla_route as CR
    from eval.carla_segment import LEAD_FULL
    lab = RL.load(os.path.join(ROOT, "routes", name + ".yaml"))
    rf = os.path.join(ROOT, "carla_bridge", name + ".json")
    assert [s["id"] for s in lab["stops"]] == CR.stop_order(rf) and lab["start"] == CR.stop_order(rf)[-1]
    assert all(s["side"] == "right" and s["shelter"] for s in lab["stops"])
    pts_xy, stops_cfg, _ = CR.load_ppt(rf)
    pts, n = CR.loop_points(pts_xy, 1, LEAD_FULL)
    r = A.RouteFrame(pts)
    for s, (k, v) in zip(lab["stops"], CR.stop_route_s(r, stops_cfg, 1, n, CR.stop_order(rf))):
        assert s["id"] == k and abs(s["s_m"] - (v - r.s[n])) <= 2.5 + 1e-6
    turns = [j["cmd"] for g in lab["legs"] for j in g["junctions"] if j["cmd"] != "S"]
    assert turns == [k[0].upper() for _, _, k, _ in CR.route_turns(r)]          # independent cross-check (polyline)
    js = [j for g in lab["legs"] for j in g["junctions"]]
    assert all(a["s_in_m"] <= b["s_in_m"] for a, b in zip(js, js[1:]))


def test_label_contents():
    ppt = RL.load(os.path.join(ROOT, "routes", "route_ppt.yaml"))
    assert [[j["cmd"] for j in g["junctions"]] for g in ppt["legs"]] == [["S", "L"], [], [], ["L"]]
    r9 = RL.load(os.path.join(ROOT, "routes", "route9.yaml"))
    assert [[j["cmd"] for j in g["junctions"]] for g in r9["legs"]] == [
        ["R"], ["R"], ["L", "R", "L"], ["L", "R", "L"], [], ["L"], ["L", "S", "R"], ["R", "S"], ["S", "S", "R", "S"]]
    assert sum(len(g["lane_changes"]) for g in r9["legs"]) == 7


def test_yaml_subset_round_trip():
    lab = dict(route="x", version=1, lap_m=100, start="a", stops=[dict(id="b", s_m=50, side="right", shelter="a, b # c")],
               legs=[dict(to="b", junctions=[dict(cmd="L", s_in_m=10, s_out_m=20)], lane_changes=[])])
    from carla_bridge.make_route_labels import dumps
    assert RL.loads(dumps(lab)) == lab


@pytest.mark.skipif(not os.path.exists(XODR), reason="Town10HD.xodr (authoring input) not on this machine")
def test_committed_labels_are_regenerated_exactly(tmp_path):
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "carla_bridge.make_route_labels", "--out", str(tmp_path)], cwd=ROOT, check=True,
                   env=dict(os.environ, PYTHONPATH=ROOT), capture_output=True)
    for n in ("route_ppt", "route9"):
        assert open(tmp_path / f"{n}.yaml").read() == open(os.path.join(ROOT, "routes", f"{n}.yaml")).read()
