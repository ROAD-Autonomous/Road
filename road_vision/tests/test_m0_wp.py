"""M0 (NEXT_ARCH 5.4): train/wp trajectory reconstruction, command labels, holdout tracks, waypoint head, and the
lathead --junction_mask option (default off). Torch parts skip without torch (box: /workspace/venv_torch/bin/python)."""
import math
import numpy as np
import pytest
from carla_bridge import adapter as A
from train.wp import traj as TJ


def _straight(n=400):
    xs = np.arange(0.0, float(n))
    return A.RouteFrame(np.c_[xs, np.zeros(n), np.zeros(n)])


def _left_circle(R=20.0, lead=50.0):
    """Straight lead-in along +x, then a left quarter circle (CARLA y right: a left turn goes to -y, yaw decreases)."""
    xs = np.arange(-lead, 0.0, 1.0); pts = [(x, 0.0, 0.0) for x in xs]
    for th in np.arange(0.0, math.pi / 2, 1.0 / R):
        pts.append((R * math.sin(th), -R * (1 - math.cos(th)), -math.degrees(th)))
    y_end = -R
    for k in range(1, 80):
        pts.append((R, y_end - k, -90.0))
    return A.RouteFrame(np.array(pts))


def test_to_bus_left_is_positive():
    f, l = TJ.to_bus(0.0, 0.0, 0.0, np.array([3.0, 0.0]), np.array([0.0, -2.0]))     # CARLA y = -2 is LEFT of +x
    assert f[0] == pytest.approx(3.0) and l[0] == pytest.approx(0.0)
    assert f[1] == pytest.approx(0.0) and l[1] == pytest.approx(2.0)


def test_future_waypoints_straight_offset_lane():
    rf = _straight(); t = np.arange(0.0, 10.0, 0.1); v = 5.0
    P = np.array([TJ.cam_pose(rf, 10.0 + v * tt, 1.0, 0.0) for tt in t])
    wp = TJ.future_wps(t, P[:, 0], P[:, 1], P[:, 2], np.ones(len(t), bool))
    assert np.allclose(wp[0, :, 0], v * 0.5 * np.arange(1, 9), atol=1e-6) and np.allclose(wp[0, :, 1], 0.0, atol=1e-6)
    assert np.isnan(wp[-1]).all()                                                        # no future at the run end
    bad = np.ones(len(t), bool); bad[20] = False                                          # an invalid future frame -> NaN
    assert np.isnan(TJ.future_wps(t, P[:, 0], P[:, 1], P[:, 2], bad)[15, 0]).all()


def test_left_turn_goes_left_and_psi_sign():
    rf = _left_circle(); t = np.arange(0.0, 6.0, 0.1)
    P = np.array([TJ.cam_pose(rf, 45.0 + 5.0 * tt, 0.0, 0.0) for tt in t])
    wp = TJ.future_wps(t, P[:, 0], P[:, 1], P[:, 2], np.ones(len(t), bool))
    assert wp[0, 7, 1] > 3.0                                                             # left turn -> LEFT +
    x, y, h = TJ.cam_pose(_straight(), 10.0, 0.0, 0.1)                                   # psi + = pointing left
    f, l = TJ.to_bus(x, y, 0.0, x + math.cos(h), y + math.sin(h))
    assert l > 0


def test_real_route_files():
    rf, s0 = TJ.route_frame("route_ppt")
    assert s0 == pytest.approx(53.0, abs=0.5) and rf.length > 640
    legs = TJ.route_legs("route_ppt")
    assert [c for g in legs for c in g["cmds"]] == ["S", "L", "L"] and legs[0]["to"] == "stop2"
    assert legs[0]["stop_s"] == pytest.approx(205 + s0)
    from train.wp import data as WD
    assert TJ.CMDS[WD.leg_first_cmd("route9", "stop3")] == "L"                            # R28 w28_r1 holdout frames


def test_frenet_track_and_dead_reckon_straight():
    rf = _straight(); t = np.arange(0.0, 5.0, 0.05); v = np.full(len(t), 4.0)
    d = np.full(len(t), -1.5)
    S, X, Y, H = TJ.frenet_track(rf, t, v, d, d, 30.0)
    assert S[-1] - S[0] == pytest.approx(4.0 * t[-1], rel=1e-3) and np.allclose(H, 0.0, atol=1e-6)
    x, y, h = TJ.dead_reckon(t, v, np.zeros(len(t)))
    assert x[-1] - x[0] == pytest.approx(4.0 * t[-1], rel=1e-6)
    wp = TJ.wp_at(t, x, y, h, 1.0)
    assert wp[3, 0] == pytest.approx(8.0, abs=1e-3) and np.isnan(TJ.wp_at(t, x, y, h, 4.0)[3]).all()


def test_frenet_track_follows_a_left_turn_on_the_centre():
    rf = _left_circle(); t = np.arange(0.0, 8.0, 0.05); v = np.full(len(t), 3.0); d = np.zeros(len(t))
    S, X, Y, H = TJ.frenet_track(rf, t, v, d, d, 40.0)
    assert S[-1] - S[0] == pytest.approx(3.0 * t[-1], rel=0.03)                           # rear axle on the centre line
    x, y, _ = rf.pose(S[-1]); assert math.hypot(X[-1] - x, Y[-1] - y) < 1e-6


def test_cv_straight():
    c = TJ.cv_straight(5.0)
    assert c.shape == (8, 2) and c[3, 0] == pytest.approx(10.0) and not c[:, 1].any()


def test_lathead_junction_mask_default_off():
    from train.lathead import dataset as D, train as T
    fr = [dict(in_junction=True, y=[1.0, 0.1, 3.0]), dict(in_junction=False, y=[0.5, 0.0, 3.0])]
    out, n = D.junction_mask(fr)
    assert n == 1 and out[0]["y"] == [None, None, None] and out[1]["y"] == [0.5, 0.0, 3.0] and fr[0]["y"][0] == 1.0
    import inspect
    assert "--junction_mask" in inspect.getsource(T.main) and 'action="store_true"' in inspect.getsource(T.main)


def test_wp_head_branches_and_loss():
    torch = pytest.importorskip("torch"); pytest.importorskip("torchvision")
    from train.wp import model as M
    net = M.WPHead((72, 224), False).eval()
    x = torch.randn(2, 3, 72, 224); v = torch.tensor([3.0, 3.0])
    with torch.no_grad():
        mu_l, b, vh = net(x, v, M.onehot(torch.tensor([0, 0])))
        mu_r, _, _ = net(x, v, M.onehot(torch.tensor([2, 2])))
    assert mu_l.shape == (2, 8, 2) and b.shape == (2, 8, 2) and vh.shape == (2,) and (b > 0).all()
    assert not torch.allclose(mu_l, mu_r)                                                # command picks the branch
    y = torch.full((2, 8, 2), float("nan")); y[0, :4] = 1.0
    l = M.loss_fn(mu_l, b, vh, y, v)
    assert torch.isfinite(l)
