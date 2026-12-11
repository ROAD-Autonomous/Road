"""R8-4b (new, synthetic): HSV traffic-light detection on rendered frames + controller stops on red, not on green."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sim.scenarios import ALL
from sim.world import Renderer, Bus, EGO_D, CAM_FWD
from road_vision.perception.traffic_light import detect_tl
from road_vision import config as C

SC = [f for f in ALL if f.__name__ == "s10_traffic_light"][0]

def _frame(s_front, t, noise=False, seed=21, v=8.0):
    sc = SC(noise); road = sc["road"]
    x, y, p = road.pose(s_front - CAM_FWD, EGO_D)
    r = Renderer(road, None, seed, noise, [], [], None); r.tlight = sc["tlight"]
    return r.render(Bus(x, y, p, v), s_front, t), r.tl_color(t), sc["tlight"]["s"] + sc["tlight"]["sig_off"] - s_front

def test_detect_colours_and_range():
    for s_front, t in ((90, 3.0), (90, 7.0), (90, 10.0), (110, 10.0)):
        img, gt, z_gt = _frame(s_front, t)
        d = detect_tl(img)
        assert d is not None and d["color"] == gt, (s_front, t, d, gt)
        assert abs(d["Z"] - z_gt) < 0.25 * z_gt, (d["Z"], z_gt)

def test_no_light_no_detection():
    sc = SC(False); road = sc["road"]
    x, y, p = road.pose(80, EGO_D)
    img = Renderer(road, None, 21, False, [], [], None).render(Bus(x, y, p, 8.0), 80 + CAM_FWD, 10.0)
    assert detect_tl(img) is None

def test_controller_red_stops_green_goes():
    from road_vision.control.planner import Controller
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, tlight=True)
    try:
        for t, want_stop in ((10.0, True), (3.0, False)):
            ctl = Controller(10.0, [])
            for _ in range(6):                       # 3-of-5 persistence
                img, _, _ = _frame(100, t)
                ctl.step(img, 8.0)
            assert (ctl.dbg["tl"]["d"] is not None) == want_stop, ctl.dbg["tl"]
    finally:
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
