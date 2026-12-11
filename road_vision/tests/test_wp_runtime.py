"""Unit tests for M5/M6 WP head runtime wiring and R4-compliant WPCommandQueue (no CARLA needed)."""
import ast
import inspect
import os
import numpy as np
import pytest

from road_vision import config as C
from road_vision.control.planner import Controller
from road_vision.nav.commands import WPCommandQueue
from road_vision.perception.wphead import WPHeadONNX, wp_pure_pursuit


def test_wp_command_queue_r4_compliance_and_transitions():
    tree = ast.parse(inspect.getsource(WPCommandQueue))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    consts = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for forbidden in ("s_in", "s_out", "s_in_m", "s_out_m", "lane_changes"):
        assert forbidden not in names and forbidden not in attrs and forbidden not in consts

    label = {
        "stops": [{"id": "s1"}, {"id": "s2"}],
        "legs": [
            {"to": "s1", "junctions": [{"cmd": "L"}, {"cmd": "R"}]},
            {"to": "s2", "junctions": [{"cmd": "S"}]},
        ],
    }
    q = WPCommandQueue(label, off_hold_s=0.1)
    assert q.current_cmd() == "L"
    assert q.step(True, dt=0.05) == "L"                     # inside junction 1
    assert q.step(False, dt=0.05, turning=True) == "L"      # still turning -> holds L
    assert q.step(False, dt=0.10, turning=True) == "L"      # still turning -> holds L
    assert q.step(False, dt=0.05, turning=False) == "L"     # brief dip (< 0.1 s) must NOT advance
    assert q.step(False, dt=0.06, turning=False) == "R"     # exited junction 1 (>= 0.1 s) -> advance to R
    assert q.step(False, dt=0.05, turning=False) == "R"     # still outside -> stays R
    assert q.step(True, dt=0.05, turning=False) == "R"      # inside junction 2
    assert q.step(False, dt=0.11, turning=False) == "S"     # leg exhausted -> fallback S
    q.anchor_leg(1)
    assert q.current_cmd() == "S"

    # Low-speed creep & post-stop odometry gating (prevents premature Leg 6 consumption while leaving bus stop)
    q2 = WPCommandQueue(label, off_hold_s=0.1)
    q2.anchor_leg(0, odo=100.0)
    assert q2.step(True, dt=0.05, turning=False, v=0.8, odo=115.0) == "L"
    assert q2.step(False, dt=0.15, turning=False, v=0.8, odo=115.2) == "L"
    assert q2.step(True, dt=0.05, turning=False, v=5.0, odo=105.0) == "L"
    assert q2.step(False, dt=0.15, turning=False, v=5.0, odo=108.0) == "L"
    assert q2.step(True, dt=0.05, turning=False, v=5.0, odo=115.0) == "L"
    assert q2.step(False, dt=0.15, turning=False, v=5.0, odo=116.0) == "R"

    # Turn-angle confirmation: false nh_on pulse with steer=0 must NOT consume L/R,
    # whereas accumulating >= 25 deg left turn advances L -> R.
    q3 = WPCommandQueue(label, off_hold_s=0.1)
    q3.anchor_leg(0, odo=0.0)
    assert q3.step(True, dt=0.05, turning=False, v=6.0, odo=20.0, steer=0.0) == "L"
    assert q3.step(False, dt=0.15, turning=False, v=6.0, odo=21.0, steer=0.0) == "L"
    assert q3.step(True, dt=0.05, turning=True, v=4.0, odo=30.0, steer=0.30) == "L"
    for k in range(25):
        assert q3.step(True, dt=0.1, turning=True, v=4.0, odo=31.0 + 0.4 * k, steer=0.30) == "L"
    assert q3.step(False, dt=0.15, turning=False, v=5.0, odo=42.0, steer=0.0) == "R"

    # Back-to-back turns where on=True NEVER drops between them:
    # completing >= 62 deg left turn + straightening (turning=False for >= 0.15 s) switches L -> R cleanly.
    q4 = WPCommandQueue(label, off_hold_s=0.6)
    q4.anchor_leg(0, odo=0.0)
    for k in range(50):
        q4.step(True, dt=0.1, turning=True, v=3.5, odo=15.0 + 0.35 * k, steer=0.40)
    assert q4.current_cmd() == "L"
    assert q4.step(True, dt=0.10, turning=False, v=4.0, odo=33.0, steer=0.02) == "L"
    assert q4.step(True, dt=0.10, turning=False, v=4.0, odo=34.0, steer=0.02) == "R"

    # Sweeping R curve with mild same-direction steer (-0.055): holds R even when on=False & turning=False,
    # and advances once straightened to -0.01 for >= 0.6 s.
    label_r = {
        "stops": [{"id": "s1"}, {"id": "s2"}],
        "legs": [
            {"to": "s1", "junctions": [{"cmd": "R"}]},
            {"to": "s2", "junctions": [{"cmd": "S"}]},
        ],
    }
    q5 = WPCommandQueue(label_r, off_hold_s=0.6)
    q5.anchor_leg(0, odo=0.0)
    for k in range(30):
        q5.step(True, dt=0.1, turning=True, v=3.5, odo=15.0 + 0.35 * k, steer=-0.35)
    assert q5.current_cmd() == "R"
    for k in range(10):
        assert q5.step(False, dt=0.1, turning=False, v=4.0, odo=26.0 + 0.4 * k, steer=-0.055) == "R"
    for k in range(5):
        assert q5.step(False, dt=0.1, turning=False, v=4.0, odo=30.0 + 0.4 * k, steer=-0.01) == "R"
    assert q5.step(False, dt=0.1, turning=False, v=4.0, odo=32.0, steer=-0.01) == "S"

    # q6: pre-turn opposite steer must not build a negative deficit, and >= 82 deg out-of-junction completes L -> R
    # even when mild same-direction steer (+0.06) persists.
    q6 = WPCommandQueue(label, off_hold_s=0.6)
    q6.anchor_leg(0, odo=0.0)
    for k in range(15):
        assert q6.step(True, dt=0.1, turning=False, v=3.0, odo=15.0 + 0.3 * k, steer=-0.08) == "L"
    assert q6._turn_deg == 0.0
    for k in range(52):
        q6.step(True, dt=0.1, turning=True, v=4.0, odo=20.0 + 0.4 * k, steer=0.40)
    assert q6.current_cmd() == "L" and q6._turn_deg >= 82.0
    assert q6.step(False, dt=0.1, turning=False, v=4.0, odo=41.0, steer=0.06) == "L"
    assert q6.step(False, dt=0.1, turning=False, v=4.0, odo=41.4, steer=0.06) == "R"


def test_wp_pure_pursuit_sign_and_bounds():
    t = np.linspace(2.0, 16.0, 8)
    mu_left = np.stack([t, 0.25 * t], axis=1)
    mu_right = np.stack([t, -0.25 * t], axis=1)
    mu_straight = np.stack([t, np.zeros_like(t)], axis=1)

    s_l = wp_pure_pursuit(mu_left, v=6.0)
    s_r = wp_pure_pursuit(mu_right, v=6.0)
    s_s = wp_pure_pursuit(mu_straight, v=6.0)
    assert s_l > 0.05
    assert s_r < -0.05
    assert abs(s_s) < 1e-6


def test_wp_head_onnx_inference_and_controller_shadow_vs_active():
    pytest.importorskip("onnxruntime")
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "wp_head.onnx")
    assert os.path.exists(model_path), f"missing {model_path}"
    head = WPHeadONNX(model_path, threads=2)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    res_l = head(img, v=5.0, cmd="L", t_stop=0.0)
    res_r = head(img, v=5.0, cmd="R", t_stop=0.0)
    assert res_l["mu"].shape == (8, 2)
    assert res_l["b"].shape == (8, 2)
    assert np.all(np.isfinite(res_l["mu"]))
    assert res_l["cmd"] == "L" and res_r["cmd"] == "R"

    old = dict(C.OPTS)
    try:
        # Shadow mode: must not alter baseline steer
        C.OPTS.update(wp_head="shadow", wp_head_every=1, wp_head_threads=2)
        ctl_s = Controller()
        st_shadow, _ = ctl_s.step(img, 5.0, 0.05)
        assert "wp_steer" in ctl_s.dbg_r25
        assert ctl_s.dbg_r25["wp_mode"] == "shadow"

        # Active mode: steer equals wp_steer
        C.OPTS.update(wp_head="active", wp_head_every=1, wp_head_threads=2)
        ctl_a = Controller()
        st_active, _ = ctl_a.step(img, 5.0, 0.05)
        assert ctl_a.dbg_r25["wp_mode"] == "active"
        assert abs(st_active - ctl_a.dbg_r25["wp_steer"]) < 1e-4
        assert abs(st_shadow - st_active) > 1e-4 or abs(ctl_s.dbg_r25["wp_steer"] - st_active) < 1e-4
    finally:
        C.OPTS.clear()
        C.OPTS.update(old)
