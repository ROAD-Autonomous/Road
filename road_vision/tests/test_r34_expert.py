"""R34 item 3: GT bus expert + triangular steering noise (carla_bridge/expert.py), harness only."""
import ast, json, math, os, types
import numpy as np
import pytest
from carla_bridge import expert as XP
from carla_bridge.adapter import RouteFrame

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def straight(n=400):
    return RouteFrame([(float(i), 0.0, 0.0) for i in range(n)])


def circle(r=20.0):
    a = np.arange(0, 2 * math.pi, 1.0 / r)
    return RouteFrame([(r * math.cos(t), r * math.sin(t), math.degrees(t) + 90.0) for t in a])


def test_pure_pursuit_steers_back_to_the_lane_centre():
    rt = straight()
    st, s, d, _ = XP.pure_pursuit(rt, 50.0, 1.0, 0.0, 5.0, 4.0)     # CARLA y + = right of a +x heading
    assert st > 0.02 and d == pytest.approx(-1.0) and s == pytest.approx(50.0)
    st, *_ = XP.pure_pursuit(rt, 50.0, -1.0, 0.0, 5.0, 4.0)
    assert st < -0.02
    st, *_ = XP.pure_pursuit(rt, 50.0, 0.0, 0.0, 5.0, 4.0)
    assert abs(st) < 1e-6


def test_curve_speed_and_idm():
    assert XP.curve_speed(straight(), 10.0) == XP.V_CRUISE
    assert XP.curve_speed(circle(20.0), 5.0) == pytest.approx(math.sqrt(XP.A_LAT * 20.0), rel=0.1)
    assert XP.idm(0.0, 8.0) > 0.9
    assert XP.idm(8.0, 8.0, gap=5.0, v_lead=0.0) == -4.0
    assert XP.idm(5.0, 8.0, gap=60.0, v_lead=5.0) > 0.0


def test_gt_lead_only_counts_actors_in_the_path():
    rt = straight()
    assert XP.gt_lead(rt, 50.0, [(70.0, 0.5, 3.0, "vehicle")]) == (pytest.approx(20.0), 3.0)
    assert XP.gt_lead(rt, 50.0, [(70.0, 3.5, 3.0, "vehicle")]) == (None, 0.0)       # next lane
    assert XP.gt_lead(rt, 50.0, [(70.0, 2.5, 1.0, "walker")])[0] == pytest.approx(20.0)
    assert XP.gt_lead(rt, 50.0, [(40.0, 0.0, 3.0, "vehicle")]) == (None, 0.0)       # behind
    g = XP.gt_lead(rt, 50.0, [(90.0, 0.0, 3.0, "vehicle"), (65.0, 0.0, 1.0, "vehicle")])
    assert g[0] == pytest.approx(15.0) and g[1] == 1.0


def test_noise_spec_parse():
    assert XP.parse_noise(None) is None and XP.parse_noise("none") is None
    c = XP.parse_noise("triangular:steer=0.3,p=0.1")
    assert c == dict(kind="triangular", steer=0.3, p=0.1, dur=1.0)
    assert XP.parse_noise("triangular:steer=0.2,p=0.5,dur=2")["dur"] == 2.0
    for bad in ("gauss:steer=0.3", "triangular:steer=2", "triangular:foo=1", "triangular:dur=0"):
        with pytest.raises(ValueError):
            XP.parse_noise(bad)


def test_triangular_noise_episodes_shape_and_rate():
    dt = 0.05
    n = XP.TriangularNoise(XP.parse_noise("triangular:steer=0.3,p=0.1"), dt, np.random.default_rng(3))
    xs = np.array([n.step() for _ in range(int(2000 / dt))])
    assert np.abs(xs).max() <= 0.3 + 1e-9
    assert 0.1 * 2000 * 0.6 < n.episodes < 0.1 * 2000 * 1.4            # ~p per second
    share = float(np.mean(xs != 0))
    assert 0.05 < share < 0.15                                         # ~p * dur
    one = XP.TriangularNoise(dict(kind="triangular", steer=0.3, p=1.0 / dt, dur=1.0), dt, np.random.default_rng(0))
    ep = [one.step() for _ in range(20)]
    k = int(np.argmax(np.abs(ep)))
    assert ep[0] == 0.0 and 8 <= k <= 11                                # rises to the peak mid-episode
    assert XP.TriangularNoise(None, dt, None).step() == 0.0


def bicycle(rt, x, y, yaw, v, steer_fn, T, L=4.0, dt=0.05):
    out = []
    for i in range(int(T / dt)):
        st = steer_fn(x, y, yaw, i)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw -= v / L * math.tan(st) * dt                               # left steer lowers CARLA yaw
        out.append(rt.project(x, y)[1])
    return np.array(out)


def test_expert_recovers_from_offset_and_from_noise_episodes():
    rt = straight(800)
    xp = XP.Expert(4.0)
    st_fn = lambda x, y, yaw, i: xp.step(rt, x, y, math.degrees(yaw), 6.0)[0]
    d = bicycle(rt, 10.0, 1.2, math.radians(-5.0), 6.0, st_fn, 25.0)
    assert abs(d[-1]) < 0.05 and np.abs(d).max() < 1.5
    xp2 = XP.Expert(4.0)
    nz = XP.TriangularNoise(XP.parse_noise("triangular:steer=0.3,p=0.3"), 0.05, np.random.default_rng(1))
    mx = math.radians(35.0)
    st2 = lambda x, y, yaw, i: xp2.step(rt, x, y, math.degrees(yaw), 6.0)[0] + nz.step() * mx
    d2 = bicycle(rt, 10.0, 0.0, 0.0, 6.0, st2, 100.0)
    assert nz.episodes >= 10 and 0.2 < np.abs(d2).max() < 2.0          # noise pushes off-centre, expert brings it back
    assert np.median(np.abs(d2)) < 0.3


def test_drive_path_never_imports_the_expert():
    for dp, _, fs in os.walk(os.path.join(ROOT, "road_vision")):
        for fn in fs:
            if fn.endswith(".py"):
                for n in ast.walk(ast.parse(open(os.path.join(dp, fn), encoding="utf-8").read())):
                    names = [a.name for a in n.names] if isinstance(n, ast.Import) else (
                        [n.module or ""] if isinstance(n, ast.ImportFrom) else [])
                    assert not any(x.startswith("carla_bridge") for x in names), (fn, names)


def test_cli_flags_and_expert_cfg():
    from eval import carla_run as R
    src = open(os.path.join(ROOT, "eval", "carla_run.py"), encoding="utf-8").read()
    assert '"--driver"' in src and '"--expert_noise"' in src
    ns = types.SimpleNamespace
    assert R.expert_cfg(ns(driver="vision", expert_noise=None, seed=0)) is None
    with pytest.raises(SystemExit):
        R.expert_cfg(ns(driver="vision", expert_noise="triangular:steer=0.3", seed=0))
    with pytest.raises(ValueError):
        R.expert_cfg(ns(driver="expert", expert_noise="bad:x=1", seed=0))
    assert R.expert_cfg(ns(driver="expert", expert_noise="triangular:steer=0.3,p=0.1", seed=4), rep=2) == dict(
        noise="triangular:steer=0.3,p=0.1", seed=6)


def test_expert_segment_with_noise_and_recorder_on_fake_carla(monkeypatch, tmp_path):
    from tests import fake_carla
    from eval import carla_route as CR, carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    sc = dict(R.route9(), v0=0.0)
    client = fake_carla.Client(); world = client.get_world()
    seg = dict(start_s=200.0, end_s=260.0, jit=(0.3, -2.0))
    r = R.run_row(client, world, fake_carla, sc, dump_root=str(tmp_path), seg=seg,
                  record=dict(dir=str(tmp_path / "rec"), hz=10.0),
                  expert=dict(noise="triangular:steer=0.3,p=2.0", seed=1))
    assert "error" not in r, r
    assert r["expert"]["noise"].startswith("triangular") and r["expert"]["episodes"] >= 1
    run = os.listdir(tmp_path / "rec")[0]
    meta = json.load(open(tmp_path / "rec" / run / "meta.json"))
    assert meta["driver"] == "expert" and meta["expert_noise"] == "triangular:steer=0.3,p=2.0"
    lab = [json.loads(x) for x in open(tmp_path / "rec" / run / "labels.jsonl")]
    from carla_bridge.recorder import EXPERT_KEYS
    assert lab and all(set(EXPERT_KEYS) <= set(x) and x["driver"] == "expert" for x in lab)
    assert any(x["noise_steer"] != 0.0 for x in lab)
    assert all(-1.0 <= x["expert_steer"] <= 1.0 for x in lab)


def test_actor_list_skips_the_ego():
    class Act:
        def __init__(self, i, x, y, vx):
            self.id = i; self.get_location = lambda: types.SimpleNamespace(x=x, y=y)
            self.get_velocity = lambda: types.SimpleNamespace(x=vx, y=0.0)
    vs = [Act(1, 0, 0, 5), Act(2, 30, 0.5, 3)]; ws = [Act(3, 40, 2, 0)]
    world = types.SimpleNamespace(get_actors=lambda: types.SimpleNamespace(
        filter=lambda p: vs if p == "vehicle.*" else ws if p == "walker.*" else []))
    assert XP.actor_list(world, 1) == [(30, 0.5, 3.0, "vehicle"), (40, 2, 0.0, "walker")]
