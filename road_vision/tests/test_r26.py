"""R26: freespace_guard recovery (creep, guard-stop cap -> stuck + escalation), guard in HOLD, color+yolop320 combination,
ppt obstacle log. All CARLA_OPTS A/B, defaults off."""
import types
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception import freespace as FS

ROAD = np.full((360, 640, 3), 128, np.uint8)            # grey asphalt (S 0, V 128 < 140)
WALL = np.full((360, 640, 3), 230, np.uint8)            # bright: not asphalt


def half(left_road=True):
    im = WALL.copy()
    if left_road:
        im[:, :250] = 128
    return im


@pytest.fixture
def opts():
    saved = dict(C.OPTS)
    C.OPTS.update(freespace_guard=True)
    yield C.OPTS
    C.OPTS.clear(); C.OPTS.update(saved)


def ctl(state="LANE"):
    from road_vision.control.planner import Controller
    p = Controller.__new__(Controller); p.dbg_r25 = {}; p.t_run = 0.0
    p.jn = types.SimpleNamespace(state=state)
    return p


def run(p, img, n, v=0.0, dt=0.05):
    out = None
    for _ in range(n):
        p.t_run += dt
        out = p._freespace(img, 0.0, v, dt)
    return out


def test_defaults_off():
    for k in ("fs_recover", "fs_hold"):
        assert not C.OPTS_DEFAULT[k] and not K.CARLA_OPTS.get(k, False)
    assert C.OPTS_DEFAULT["fs_stop_cap"] == 8.0 and C.OPTS_DEFAULT["fs_source"] == "color"


def test_recovery_creeps_at_1p5_on_best_arc(opts):
    from road_vision.control.planner import FS_REC_V
    opts.update(fs_recover=True)
    p = ctl()
    st, cap = run(p, half(True), 5, v=3.0)
    assert cap == FS_REC_V and st > 0.0 and p.dbg_r25["fs_rec"] == 1      # left (+) is the road
    st, cap = run(p, ROAD, 3, v=1.5)                    # guard clears but recovery is latched for FS_REC_HOLD_S
    assert cap == FS_REC_V
    st, cap = run(p, ROAD, 30, v=1.5)
    assert cap is None and p.dbg_r25["fs_rec"] == 0


def test_guard_stop_past_cap_is_stuck_and_escalates(opts):
    from road_vision.control.planner import FS_ESC_V
    opts.update(fs_recover=True, fs_stop_cap=8.0)
    p = ctl()
    assert run(p, WALL, 20)[1] == 0.0 and not p.fs_stuck              # no road anywhere: guard stop
    run(p, WALL, int(8.0 / 0.05) - 15)
    assert p.fs_stuck and p.dbg_r25["fs_stuck"] == 1                    # > 8 s standing -> stuck (scorer: not deliberate)
    assert run(p, WALL, 1)[1] == 0.0                                    # no road at all: escalation cannot creep
    im = WALL.copy(); im[:, :120] = 128                                 # a little road at the left edge
    p2 = ctl(); run(p2, im, 200)
    assert p2.fs_esc and run(p2, im, 1)[1] == FS_ESC_V                  # escalation creeps on the best arc
    run(p2, im, 1, v=0.8)
    assert not p2.fs_stuck and p2.fs_esc                                # moving clears stuck, escalation stays latched


def test_without_recover_guard_stop_is_unchanged(opts):
    p = ctl()
    assert run(p, WALL, 300)[1] == 0.0 and not hasattr(p, "fs_stuck") or not p.fs_stuck


def test_guard_in_hold_only_with_fs_hold(opts):
    p = ctl("HOLD")
    assert run(p, WALL, 5)[1] is None and p.dbg_r25["fs_on"] == 0
    opts.update(fs_hold=True)
    p = ctl("HOLD")
    assert run(p, WALL, 5)[1] == 0.0 and p.dbg_r25["fs_on"] == 1


class _Y:
    def __init__(self, m):
        self.m = m

    def step(self, img, t):
        return self.m


def test_color_plus_yolop_asks_yolop_only_when_color_uncertain(opts, monkeypatch):
    opts.update(fs_source="color+yolop320")
    no = np.zeros((360, 640), bool)
    seq = iter([])
    monkeypatch.setattr(FS, "corridor", lambda m, k: next(seq) if m.dtype == bool and m is not no else 0.0)
    def frames(fc, fy_mask, n=5):
        nonlocal seq
        p = ctl(); p._yolop = _Y(fy_mask)
        out = None
        for _ in range(n):
            seq = iter([fc])
            p.t_run += 0.05
            out = p._freespace(ROAD, 0.0, 3.0, 0.05)
        return p
    monkeypatch.setattr(FS, "best_arc", lambda m, k: (0.0, 1.0))
    monkeypatch.setattr(FS, "d_right", lambda *a, **k: None)
    assert frames(0.2, None).dbg_r25["fs_on"] == 1                     # color sure: not road (YOLOP stale)
    assert frames(0.4, no).dbg_r25["fs_on"] == 1                       # color uncertain, YOLOP not drivable -> trigger
    assert frames(0.4, None).dbg_r25["fs_on"] == 0                     # uncertain, YOLOP stale -> color alone (road)
    assert frames(0.5, no).dbg_r25["fs_on"] == 0                       # color sure road: YOLOP ignored


def test_obstacle_log_ego_frame():
    from eval import carla_run as R
    L = lambda x, y: types.SimpleNamespace(x=x, y=y)
    mk = lambda i, t, x, y: types.SimpleNamespace(id=i, type_id=t, get_location=lambda: L(x, y), get_velocity=lambda: L(0, 0))
    acts = [mk(1, "vehicle.ego", 0, 0), mk(2, "vehicle.carlamotors.bus", 20, 3), mk(3, "vehicle.tesla.model3", -10, 0)]
    world = types.SimpleNamespace(get_actors=lambda: types.SimpleNamespace(filter=lambda q: acts))
    tf = types.SimpleNamespace(location=L(0, 0), rotation=types.SimpleNamespace(yaw=0.0))
    assert R.obst_str(world, acts[0], tf) == "carlamotors.bus 20.0/+3.0/0.0"


def test_dump_fields():
    from eval import carla_dump
    for k in ("fs_frac_c", "fs_frac_y", "fs_rec", "fs_stop_s", "fs_stuck", "fs_esc", "obst"):
        assert k in carla_dump.FIELDS
    assert carla_dump._r("bus 1/2/0") == "bus 1/2/0"
