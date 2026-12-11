"""R13-C route_ppt_scen: sim rows on route_ppt segments (CARLA 미검증: fake_carla only)."""
import math, types
import numpy as np
import pytest
from tests import fake_carla
from eval import carla_route as CR
from eval import carla_run as R


def square_loop(side=200.0, r=15.0, long_side=300.0):
    """Closed rounded rectangle, counter-clockwise in (x, y), ~1 m spacing."""
    pts = []
    def line(a, b):
        n = int(math.hypot(b[0] - a[0], b[1] - a[1]))
        pts.extend([(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)])
    def arc(c, a0):
        n = int(r * math.pi / 2)
        pts.extend([(c[0] + r * math.cos(a0 + k * math.pi / 2 / n), c[1] + r * math.sin(a0 + k * math.pi / 2 / n)) for k in range(n)])
    W, H = long_side, side
    line((r, 0), (W - r, 0)); arc((W - r, r), -math.pi / 2)
    line((W, r), (W, H - r)); arc((W - r, H - r), 0)
    line((W - r, H), (r, H)); arc((r, H - r), math.pi / 2)
    line((0, H - r), (0, r)); arc((r, r), math.pi)
    pts.append(pts[0])
    return np.array(pts)


def test_window_wraps_the_loop_and_straightest_event_is_on_a_side():
    p, closed = CR.loop_xy(square_loop(), 1)
    assert closed
    w = CR.window_points(p, closed, len(p) - 10, 100.0)        # wraps past the loop end
    assert abs(sum(math.dist(a[:2], b[:2]) for a, b in zip(w, w[1:])) - 100.0) < 1.5
    i0, turn = CR.straightest_window(p, closed, 400.0, (100.0, 170.0))
    w = CR.window_points(p, closed, i0, 400.0)
    d = np.r_[0.0, np.cumsum([math.dist(a[:2], b[:2]) for a, b in zip(w, w[1:])])]
    ev = [e for e, dd in zip(w, d) if 100.0 <= dd <= 170.0]
    yaws = {round(e[2]) for e in ev}
    assert math.degrees(turn) < 1.0 and len(yaws) == 1                 # the actors meet the bus on a straight side
    with pytest.raises(RuntimeError):
        CR.window_points(p, closed, 0, 5000.0)                        # longer than one lap


class Light:
    def __init__(self, i, x, y, yaw):
        self.id = i
        self.wp = types.SimpleNamespace(transform=fake_carla.Transform(fake_carla.Location(x, y, 0.0), fake_carla.Rotation(yaw=yaw)))
    def get_stop_waypoints(self): return [self.wp]


def test_tl_window_uses_a_real_light_on_the_route():
    xs = np.arange(0.0, 1500.0, 1.0); p = np.c_[xs, np.zeros_like(xs)]
    lights = [Light(1, 600.0, 40.0, 0.0),          # off the route (another road)
              Light(2, 700.0, 0.5, 180.0),         # on the route, opposite direction
              Light(3, 800.0, 0.4, 2.0)]           # on the route, same direction -> chosen
    world = types.SimpleNamespace(get_actors=lambda: types.SimpleNamespace(filter=lambda q: lights if "traffic_light" in q else []))
    i0, tl, info = CR.tl_window(world, p, False, 150.0, 300.0)
    assert tl.id == 3 and i0 == 650 and info["ppt_idx"] == 800 and info["d_m"] == 0.4
    with pytest.raises(RuntimeError):
        CR.tl_window(types.SimpleNamespace(get_actors=lambda: types.SimpleNamespace(filter=lambda q: lights[:2])), p, False, 150.0, 300.0)


def test_rows_and_rows_flag():
    names = R.expand_rows("lane_only,route_ppt_scen")
    assert names == ["lane_only"] + ["ppt_" + n for n in ("s1_jaywalk", "s2_crosswalk_late", "s3_occluded", "s7_jam",
                                                          "s8_hard_brake", "s9_cut_in", "s10_traffic_light")]
    tab = {sc["name"]: sc for sc in R.scenario_table(extra=True)}
    assert set(R.PPT_SCEN_ROWS) <= set(tab) and set(R.PPT_SCEN_ROWS) <= set(R.EXTRA_ROWS)
    for n in R.PPT_SCEN_ROWS:
        sc = tab[n]
        assert sc["ppt_seg"] and not sc.get("ppt") and not sc.get("opts", {}).get("lane_mem")
    assert tab["ppt_s10_traffic_light"]["tlight"]["s"] == 120.0
    assert R.ppt_event_m(tab["ppt_s3_occluded"]) == (122.5 - 50.0, 122.5 + 20.0)


@pytest.mark.parametrize("name", ["ppt_s10_traffic_light", "ppt_s1_jaywalk"])
def test_ppt_scen_row_runs_on_fake_carla(monkeypatch, name):
    xs = np.arange(0.0, 1500.0, 1.0)
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (np.c_[xs, np.zeros_like(xs)], {}, 1.0))
    sc = {s["name"]: s for s in R.scenario_table(extra=True)}[name]
    sc["max_t"] = 6.0
    client = fake_carla.Client(); world = client.get_world()
    r = R.run_row(client, world, fake_carla, sc)
    seg = r["ppt_segment"]
    assert r["scenario"] == name and seg["y_sign"] == 1 and seg["yaw_diff_median_deg"] < 1.0
    if name == "ppt_s10_traffic_light":
        assert seg["ppt_idx"] == 600 and r["tl_red_run"] is not None
        need = R.route_need_m(sc) + 6.0 + R.preroll_m(sc)
        assert abs(seg["ppt_start_idx"] - (600 - (sc["tlight"]["s"] - (sc["start_s"] + R.CAM_FWD) + 6.0 + R.preroll_m(sc)))) <= 1
        assert r["route_len_m"] == pytest.approx(need, abs=1.5)
    else:
        assert "event_turn_deg" in seg and seg["event_turn_deg"] < 1.0
