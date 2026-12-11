"""R34 item 7: intersection type GT from the xodr lane graph and the camera branch cue (research/junction_type)."""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research", "junction_type"))
import jt_gt as J
import jt_vision as V

XODR = "/workspace/road_bus_app/tools/Town10HD.xodr"


def test_type_of():
    assert J.type_of({"L", "S", "R"}) == "cross" and J.type_of({"L", "S"}) == "T_left" and J.type_of({"S", "R"}) == "T_right"
    assert J.type_of({"L", "R"}) == "T_stem" and J.type_of({"L"}) == "curve" and J.type_of({"S"}) == "none"
    assert J.type_of({"L", "S", "R"}, n_app=5) == "plaza" and set(J.TYPES) >= {"none", "cross", "plaza"}


def synth_mask(kind):
    """Asphalt mask drawn through the drive stack's ground model: own road |Y| < 3.5 m, a cross road X 20-30 m."""
    from road_vision import config as C
    from road_vision.perception import distance as D
    m = np.zeros((C.IMG_H, C.IMG_W), bool)
    v, u = np.mgrid[0:C.IMG_H, 0:C.IMG_W]
    below = v > C.CY + 0.5
    X = np.where(below, C.F * C.CAM_H / np.maximum(v - C.CY, 1e-3), np.inf)
    Y = (C.CX - u) * X / C.F
    own = (np.abs(Y) < 3.5) & (X < (90 if "S" in kind else 30))
    cross = (X >= 20) & (X <= 30) & (((Y > 0) & ("L" in kind)) | ((Y < 0) & ("R" in kind))) & (np.abs(Y) < 30)
    m[below & (own | cross)] = True
    return m


@pytest.mark.parametrize("kind", ["LSR", "LR", "LS", "SR", "S"])
def test_camera_cue_reads_the_branches_of_a_synthetic_junction(kind):
    assert V.classify(V.features(synth_mask(kind)), dict(delta=5.0, band=4.0, sfar=50.0)) == kind


def test_fwd_reach_and_extent():
    f = V.features(synth_mask("LR"))
    assert 28.0 <= f["straight"] <= 31.0
    assert f["L"][V.XS.tolist().index(25.0)] > 20.0 and f["L"][V.XS.tolist().index(8.0)] == pytest.approx(3.5, abs=0.3)


@pytest.mark.skipif(not os.path.exists(XODR), reason="Town10HD.xodr (authoring input) not on this machine")
def test_route_ppt_junction_types_from_the_lane_graph():
    from carla_bridge import route_gen as RG
    net = RG.Net(XODR)
    ps = J.route_passes(net, os.path.join(ROOT, "carla_bridge", "route_ppt.json"), XODR)
    got = [(round(a), cmd, ty, op) for a, b, cmd, ty, op, _ in ps]
    assert got == [(54, "S", "cross", "LSR"), (115, "L", "T_stem", "LR"), (535, "L", "T_left", "LS")]


def test_recorder_junction_opts_from_the_carla_map():
    from types import SimpleNamespace as NS
    from carla_bridge import recorder as RC

    def W(road, lane, junc=False, yaw=0.0, nxt=None, prev=None, junction=None):
        w = NS(road_id=road, lane_id=lane, is_junction=junc, transform=NS(rotation=NS(yaw=yaw)))
        w.next = lambda d: nxt() if nxt else []
        w.previous = lambda d: prev() if prev else []
        w.get_junction = lambda: junction
        return w
    before = W(5, -1)
    other = W(9, -1)
    pairs = [(W(100, -1, True, 0.0, prev=lambda: [before]), W(101, -1, False, -90.0)),    # left
             (W(102, -1, True, 0.0, prev=lambda: [before]), W(103, -1, False, 2.0)),      # straight
             (W(104, -1, True, 90.0, prev=lambda: [other]), W(105, -1, False, 180.0)),    # from another road
             (W(106, 1, True, 0.0, prev=lambda: [W(5, 1)]), W(107, 1, False, 90.0))]       # our road, other direction
    jn = NS(get_waypoints=lambda lt: pairs)
    jw = W(100, -1, True, junction=jn)
    before.next = lambda d: [jw]
    start = W(5, -1, nxt=lambda: [before])
    assert RC.junction_opts(start, 2) == "LS"
    assert RC.junction_opts(jw, 2) is None and RC.junction_opts(None, 2) is None
    assert "jt_opts" in RC.LABEL_KEYS
