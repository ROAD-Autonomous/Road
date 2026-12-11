"""R34 item 5: random valid bus loops (carla_bridge/route_gen.py) in the 534d0c5 route json + label yaml formats."""
import json, math, os
import numpy as np
import pytest
from carla_bridge import route_gen as RG, xodr_lanes as XL
from road_vision.nav import route_label as RL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XODR = "/workspace/road_bus_app/tools/Town10HD.xodr"


def ring_xodr(path, W=260.0, H=200.0, R=12.0):
    """A two-way rectangular ring road (lanes +-1 driving 3.5 m, +-2 sidewalk), corners = junction arcs."""
    lane = lambda i, t: (f'<lane id="{i}" type="{t}" level="false"><width sOffset="0" a="{3.5 if t == "driving" else 2.0}" '
                         f'b="0" c="0" d="0"/></lane>')
    lanes = (f'<lanes><laneSection s="0"><left>{lane(2, "sidewalk")}{lane(1, "driving")}</left>'
             f'<center><lane id="0" type="none" level="false"/></center>'
             f'<right>{lane(-1, "driving")}{lane(-2, "sidewalk")}</right></laneSection></lanes>')
    roads, x, y, h, rid = [], R, 0.0, 0.0, 1
    for side in (W, H, W, H):
        L = side - 2 * R
        roads.append(f'<road name="" length="{L}" id="{rid}" junction="-1"><planView><geometry s="0" x="{x}" y="{y}" '
                     f'hdg="{h}" length="{L}"><line/></geometry></planView>{lanes}</road>')
        x, y = x + L * math.cos(h), y + L * math.sin(h); rid += 1
        La = math.pi * R / 2
        roads.append(f'<road name="" length="{La}" id="{rid}" junction="{rid}"><planView><geometry s="0" x="{x}" y="{y}" '
                     f'hdg="{h}" length="{La}"><arc curvature="{1 / R}"/></geometry></planView>{lanes}</road>')
        x, y = x + R * (math.sin(h + math.pi / 2) - math.sin(h)), y - R * (math.cos(h + math.pi / 2) - math.cos(h))
        h += math.pi / 2; rid += 1
    open(path, "w").write('<?xml version="1.0"?><OpenDRIVE><header revMajor="1" revMinor="4"/>' + "".join(roads) + "</OpenDRIVE>")
    return path


@pytest.fixture(scope="module")
def ring(tmp_path_factory):
    return RG.Net(ring_xodr(str(tmp_path_factory.mktemp("x") / "Ring.xodr")))


def test_ring_lane_graph(ring):
    P = ring.P
    assert len(P) == 16 and all(p["curb"] for p in P)          # one driving lane each way = the curb lane
    assert all(len(ring.G[i]) == 1 for i in range(len(P)))       # each lane continues into exactly one lane
    c = RG.stop_candidates(ring)
    assert c and all(P[k[0]]["junction"] == "-1" for k in c)
    J = ring.J
    assert min(np.hypot(J[:, 0] - k[2], J[:, 1] - k[3]).min() for k in c) >= RG.JUNC_CLEAR_M


def test_ring_route_is_valid_and_round_trips(ring, tmp_path):
    rj, info = RG.generate(ring, 7, "ring_gen_s7")
    assert 6 <= len(rj["stops"]) <= 9 and rj["stop_order"][-1] == "stop1"
    P = np.asarray(rj["points"])
    assert np.hypot(*(P[0] - P[-1])) < 1e-6 and math.hypot(P[0, 0] - rj["stops"][0]["position"][0],
                                                           P[0, 1] - rj["stops"][0]["position"][1]) < 1.5
    assert RG.LAP_MIN <= rj["lap_m"] <= RG.LAP_MAX
    for st in rj["stops"]:
        d = np.hypot(P[:, 0] - st["position"][0], P[:, 1] - st["position"][1]).min()
        pr = st["prop"]; dp = math.hypot(pr["x"] - st["position"][0], pr["y"] - st["position"][1])
        assert d < 1.0 and pr["blueprint"] == "static.prop.busstop" and dp == pytest.approx(3.5 / 2 + RG.PROP_OFF_M, abs=0.05)
    jp, yp, lab = RG.write(str(tmp_path), rj, ring.xodr)
    assert RL.load(yp) == lab and lab["start"] == "stop1" and [s["id"] for s in lab["stops"]] == rj["stop_order"]
    s_m = [s["s_m"] for s in lab["stops"]]
    assert s_m == sorted(s_m) and len(set(s_m)) == len(s_m)
    cmds = [j["cmd"] for g in lab["legs"] for j in g["junctions"]]
    assert len(cmds) == 4 and len(set(cmds)) == 1 and cmds[0] in "LR"   # one way round the ring: four equal turns
    again, _ = RG.generate(ring, 7, "ring_gen_s7")
    assert again == rj                                                   # same seed, same route


def test_prop_is_on_the_right_curb(ring):
    rj, _ = RG.generate(ring, 3, "ring_gen_s3")
    P = np.asarray(rj["points"])
    for st in rj["stops"]:
        i = int(np.argmin(np.hypot(P[:, 0] - st["position"][0], P[:, 1] - st["position"][1])))
        f = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
        rx, ry = -f[1], f[0]                                             # CARLA right of heading (dx, dy)
        assert (st["prop"]["x"] - P[i, 0]) * rx + (st["prop"]["y"] - P[i, 1]) * ry > 0


def test_validity_checks():
    sq = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [0, 0]], float)
    t = np.linspace(0, 1, 50)[:, None]
    pts = np.vstack([a + t * (b - a) for a, b in zip(sq[:-1], sq[1:])])
    assert not RG.self_overlap(pts)
    assert RG.self_overlap(np.vstack([pts, pts[:60] + 0.5]))           # same place, same direction twice
    assert RG.max_turn_deg(pts) < 100
    hair = np.vstack([np.c_[np.linspace(0, 50, 51), np.zeros(51)], np.c_[np.linspace(50, 0, 51), np.full(51, 3.0)]])
    assert RG.max_turn_deg(hair) > 150


def test_cli_errors(tmp_path):
    with pytest.raises(SystemExit):
        RG.main(["--xodr", str(tmp_path / "missing.xodr")])
    with pytest.raises(SystemExit):
        RG.main(["--carla_root", "", "--town", "Town10HD"])


@pytest.mark.skipif(not os.path.exists(XODR), reason="Town10HD.xodr (authoring input) not on this machine")
def test_town10_seed1_matches_the_committed_example(tmp_path):
    net = RG.Net(XODR)
    rj, info = RG.generate(net, 1, "town10hd_gen_s1")
    jp, yp, lab = RG.write(str(tmp_path), rj, XODR)
    ref = os.path.join(ROOT, "routes", "gen")
    assert open(jp).read() == open(os.path.join(ref, "town10hd_gen_s1.json")).read()
    assert open(yp).read().splitlines()[2:] == open(os.path.join(ref, "town10hd_gen_s1.yaml")).read().splitlines()[2:]
    assert 6 <= len(rj["stops"]) <= 9 and set(json.load(open(os.path.join(ROOT, "carla_bridge", "route9.json")))) <= set(rj)
    dev = [min(XL.project(p["pts"], q)[0] for p in net.P) for q in np.asarray(rj["points"])[::5]]
    assert np.percentile(dev, 95) < 0.3 and max(dev) < 2.0             # on lane centres (lane-change blends < 2 m)


def test_harness_row_label_path_and_props(tmp_path, monkeypatch):
    from eval import carla_run as R
    from tests import fake_carla
    assert R.label_path("route9.json").endswith(os.path.join("routes", "route9.yaml"))
    g = str(tmp_path / "x_gen_s1.json")
    assert R.label_path(g) == str(tmp_path / "x_gen_s1.yaml")
    monkeypatch.setattr(R, "ROUTE_JSON", g)
    names = [sc["name"] for sc in R.scenario_table(extra=True)]
    assert names[-1] == "route_gen" and R.route_gen()["route_file"] == g
    monkeypatch.setattr(R, "ROUTE_JSON", None)
    assert "route_gen" not in [sc["name"] for sc in R.scenario_table(extra=True)]
    w = fake_carla.World()
    stops = {"stop1": dict(id="stop1", position=[0, 0], prop=dict(blueprint="static.prop.busstop", x=1.0, y=2.0, yaw=90.0)),
             "stop2": dict(id="stop2", position=[5, 0])}
    acts = R.busstop_props(w, fake_carla, stops, -1)
    assert len(acts) == 1 and acts[0].type_id == "static.prop.busstop"
    tf = acts[0].get_transform()
    assert (tf.location.x, tf.location.y, tf.rotation.yaw) == (1.0, -2.0, -90.0)


def test_xodr_from_a_running_carla(tmp_path, monkeypatch):
    import sys, types
    fake = types.SimpleNamespace(Client=lambda h, p: types.SimpleNamespace(
        set_timeout=lambda s: None,
        get_world=lambda: types.SimpleNamespace(get_map=lambda: types.SimpleNamespace(
            name="Carla/Maps/Town10HD_Opt", to_opendrive=lambda: "<OpenDRIVE/>"))))
    monkeypatch.setitem(sys.modules, "carla", fake)
    p = RG.xodr_from_carla("127.0.0.1:2000", str(tmp_path))
    assert p.endswith("Town10HD.xodr") and open(p).read() == "<OpenDRIVE/>"
