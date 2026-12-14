"""Track B Control, Korean Road Traffic Law, RTOR HOLD_CROSS_VEH, Lateral Discipline & Forensic Safety Tests.

Validates:
  1. R1 Pure-Vision AST & signature invariants across all modularized control submodules
     (planner.py, tl_fsm.py, lateral_guard.py, longitudinal_acc.py, stop_dock.py).
  2. Korean Road Traffic Act compliance:
       - Red light full stop & yellow dilemma-zone stop vs commit + new far red reset
       - RTOR PAUSE_3S -> HOLD_CROSS_VEH (starting at rtor_pause_s >= 2.5s via side_vision left_cam) -> GO_AFTER_3S
       - RTOR GO_PED_RED also yielding to left cross-traffic near stop line (d <= 8.5m)
       - tl_noev_s / tl_lost protection during PAUSE_3S & HOLD_CROSS_VEH, anti-deadlock max_hold_s
       - S/L never RTOR; crosswalk pedestrian resets pause to HOLD_PED
  3. Forensic Right-Turn & Left-Turn Discipline (Hotspots A s=1732..1810m & B s=650..700m):
       - wp_ld_min_fsd=5.0 eliminates low-speed / night pure-pursuit inside over-cut
       - red_r_prestop & red_r_pullout prevent -0.429 pre-crank at tl_id=17 / tl_id=10
       - _wp_rturn_tight release at -56 deg, fallback floor start at -24 deg, leftward unlock <= -75 deg,
         and post-90-deg weak tail-drift unwind (without touching continuing 118-deg curves)
       - Progressive wide-boulevard left-turn envelope (0.30 entry -> 0.37 apex)
       - Unified inequality-constrained aux_corridor_guard
  4. Zero pre_stop_ped_aeb & Zero unnecessary_brakes WITHOUT reducing S1/S2/S3/S8 safety margins:
       - Exact replays of clearnight_rs stop7, midrain_rs stop9, hardrain_rs stop5, midrainnight_rs s=1581 ghost
       - Real crossing S1/S2/S3 pedestrians still trigger immediate comfort + emergency AEB
       - Exact replays of clear_rs s=1577 standstill launch, hardrain_rs s=1555 sharp-turn sweep,
         and clearnight_rs adaptive_wx post-AEB drag clamp
  5. Stop-docking polymorphic side-camera input & DwellSideMonitor integration.
"""
import ast
from collections import deque
import inspect
import os
import types

import numpy as np
import pytest

from road_vision import config as C
from road_vision.control import lateral_guard, longitudinal_acc, planner as P, stop_dock, tl_fsm
from road_vision.perception import dl_detector, side_vision


CONTROL_DIR = os.path.dirname(os.path.abspath(P.__file__))
CONTROL_MODULES = ("planner.py", "tl_fsm.py", "lateral_guard.py", "longitudinal_acc.py", "stop_dock.py")


@pytest.fixture
def fsd_opts():
    saved = dict(C.OPTS)
    try:
        C.OPTS.update(C.OPTS_DEFAULT)
        C.OPTS.update(
            det_backend="yolo11n",
            fsd_smooth=True,
            tlight=True,
            rtor_kr=True,
            rtor_cross_check=True,
            rtor_cross_check_s=2.50,
            rtor_cross_max_hold_s=8.0,
            wp_head="active",
            wp_ld_min_fsd=3.5,
            wp_yellow_guard=True,
            wp_lat_assist=True,
            ped_far_gate=True,
            ped_behind_gate=True,
            ped_unseen_release=True,
            yield_latch=True,
            tl_noev_s=2.5,
            tl_hold_max_s=25.0,
        )
        yield C.OPTS
    finally:
        C.OPTS.clear()
        C.OPTS.update(saved)


# ---------------------------------------------------------------------------
# 1. R1 Pure-Vision & Modularity Integrity
# ---------------------------------------------------------------------------

def test_control_submodules_r1_pure_vision_ast():
    banned_roots = {"carla", "sim", "eval", "road_bus_app"}
    banned_calls = {"eval", "exec", "compile"}
    for fname in CONTROL_MODULES:
        path = os.path.join(CONTROL_DIR, fname)
        assert os.path.exists(path), f"Missing control submodule: {fname}"
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned_roots, f"{fname} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    assert node.module.split(".")[0] not in banned_roots, f"{fname} imports from {node.module}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in banned_calls, f"{fname} calls {node.func.id}()"
    planner_src = open(os.path.join(CONTROL_DIR, "planner.py"), encoding="utf-8").read()
    assert "gt_yaw" not in planner_src
    assert list(inspect.signature(P.Controller.__init__).parameters) == [
        "self", "cruise", "commands", "occlusion_limit", "nav_dist"
    ]
    assert list(inspect.signature(P.Controller.step).parameters) == ["self", "img", "v", "dt", "side"]


def test_controller_backwards_api_exports():
    for attr in (
        "FS_V", "FS_REC_V", "FS_ESC_V", "FS_LANE_TH", "FS_LANE_V", "PS_V", "A_CW_FF_MAX",
        "slew_step", "yellow_left", "occ_vcap", "detect_stop_line", "detect_vehicles", "detect_tl",
    ):
        assert hasattr(P, attr), f"Missing backwards export planner.{attr}"
    ctl = P.Controller()
    for meth in (
        "step", "set_side_frames", "needs_rtor_left_cam", "sync_external_accel", "stop_lane_ok",
        "_tl_logic", "_ped_conflict", "_filter_lat_head", "_aux_corridor_guard",
        "_depart_logic", "_stopgo_depart", "_side_vehicles", "_lead_yolo_gate",
    ):
        assert hasattr(ctl, meth), f"Missing Controller.{meth}"


# ---------------------------------------------------------------------------
# 2. Korean Road Traffic Law + RTOR HOLD_CROSS_VEH
# ---------------------------------------------------------------------------

def _make_tl_ctl():
    ctl = P.Controller(cruise=8.3)
    ctl.tl = tl_fsm.init_tl_state(fsd=True)
    ctl.dbg_r25["wp_cmd"] = "R"
    ctl.cw_d = None
    return ctl


def test_rtor_pause3s_hold_cross_veh_and_release_via_set_side_frames(fsd_opts, monkeypatch):
    ctl = _make_tl_ctl()
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    busy_left = np.full((270, 480, 3), 200, dtype=np.uint8)
    clear_left = np.full((270, 480, 3), 10, dtype=np.uint8)

    veh_tl_state = {"det": {"color": "red", "box": (300, 40, 18, 42), "Z": 31.0, "score": 0.90, "p_cls": 0.98}}
    monkeypatch.setattr(dl_detector, "detect_tl_yolo", lambda _img, _yh, already_active=False: veh_tl_state["det"])
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda _img, _yh: {"color": "green", "box": (420, 90, 14, 28)})
    monkeypatch.setattr(P, "detect_stop_line", lambda _img, _lc, _yh: (290, 6.0))

    left_calls = []

    def fake_left_det(left_bgr, conf=None, size="192x320", mode="rtor"):
        left_calls.append((mode, int(left_bgr[0, 0, 0])))
        if int(left_bgr[0, 0, 0]) > 100:
            return True, [{"box": [285, 118, 72, 54], "dist_est_m": 11.2, "conf": 0.81}]
        return False, []

    monkeypatch.setattr(side_vision, "detect_left_passing_vehicles", fake_left_det)
    ctl.set_side_frames(left_bgr=busy_left)

    # Lock red light (4 ticks)
    for _ in range(4):
        v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
    assert ctl.tl["col"] == "red"
    assert ctl.tl["rtor_state"] == "PAUSE_3S"

    # Advance to t = 2.40s (44 more ticks @ 0.05s -> total 48 ticks? Wait: pause starts on lock tick #4 = 0.05s)
    # Run until rtor_pause_s is ~2.40s: left camera MUST NOT have been called yet (0 ms overhead before 2.50s)
    while ctl.tl["rtor_pause_s"] < 2.38:
        v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
        assert v_tl == 0.0
        assert ctl.tl["rtor_state"] == "PAUSE_3S"
    assert len(left_calls) == 0, "Left cross-traffic scan must not run before rtor_cross_check_s (2.50s)"
    assert ctl.needs_rtor_left_cam() is True, "needs_rtor_left_cam should pre-warm right before 2.50s"

    # Drop front overhead TL out of FOV (simulating near-side gantry leaving top of frame at stop line!)
    # Run for 3.2s (> tl_noev_s = 2.5s!) while left cross-traffic is approaching -> MUST hold in HOLD_CROSS_VEH!
    veh_tl_state["det"] = None
    for _ in range(64):  # 3.2s
        v_tl, a_tl = ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
        if ctl.tl["rtor_pause_s"] >= 2.50:
            assert ctl.tl["rtor_state"] == "HOLD_CROSS_VEH"
            assert v_tl == 0.0
            assert a_tl == -1.50
    assert ctl.tl["col"] == "red", "tl_noev_s=2.5 must NOT drop an active HOLD_CROSS_VEH wait"
    assert ctl.tl["rtor_state"] == "HOLD_CROSS_VEH"
    assert ctl.tl["cross_veh_count"] == 1
    assert ctl.tl["cross_veh_min_dist"] == pytest.approx(11.2, abs=0.05)
    assert ctl.dbg_r25["tl_rtor_cross_n"] == 1
    assert ctl.dbg_r25["tl_rtor_cross_dist"] == pytest.approx(11.2, abs=0.05)
    assert len(ctl.tl["cross_veh_boxes"]) == 1
    assert all(m == "rtor" for m, _ in left_calls)

    # Left cross-traffic clears -> after clear_s (0.60s), releases cleanly to GO_AFTER_3S!
    ctl.set_side_frames(left_bgr=clear_left)
    released = False
    for _ in range(20):  # up to 1.0s
        v_tl, a_tl = ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
        if v_tl is None and ctl.tl["rtor_state"] == "GO_AFTER_3S":
            released = True
            break
    assert released, "RTOR must transition HOLD_CROSS_VEH -> GO_AFTER_3S once left cross-street clears"
    assert ctl.tl["cross_veh_boxes"] == []
    assert ctl._tl_red_r_launch_odo == pytest.approx(ctl.odo)


def test_rtor_pause_ped_red_strict_2026_full_stop_and_cross_traffic(fsd_opts, monkeypatch):
    """2026 Korean Road Traffic Act [Schedule 2] strict RTOR on ped_tl=='red':
    1. Rolling approach (v=4.0 m/s) NEVER releases — MUST stop behind stop line (PAUSE_PED_RED, pause=0.0).
    2. Stopped behind stop line: holds PAUSE_PED_RED; left-cam stays idle (< 1.00s, 0ms overhead); needs_rtor_left_cam
       activates at >= 0.70s; at >= 1.00s scans left_bgr -> HOLD_CROSS_VEH when car approaches!
    3. Once cross-traffic clears and pause >= 1.55s -> releases cleanly with GO_AFTER_PAUSE + tl_rtor_target_s=1.55."""
    ctl = _make_tl_ctl()
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    busy_left = np.full((270, 480, 3), 220, dtype=np.uint8)
    clear_left = np.full((270, 480, 3), 5, dtype=np.uint8)

    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda _img, _yh, already_active=False: {"color": "red", "box": (300, 40, 18, 42), "Z": 31.0, "score": 0.90, "p_cls": 0.98},
    )
    monkeypatch.setattr(
        dl_detector, "detect_ped_tl_yolo",
        lambda _img, _yh: {"color": "red", "box": (420, 90, 14, 28)},
    )
    line_dist = {"z": 12.0}
    monkeypatch.setattr(P, "detect_stop_line", lambda _img, _lc, _yh: (270, line_dist["z"]))

    left_calls = []

    def fake_left_det(left_bgr, conf=None, size="192x320", mode="rtor"):
        left_calls.append(int(left_bgr[0, 0, 0]))
        return (True, [{"box": [290, 120, 70, 50], "dist_est_m": 12.0, "conf": 0.8}]) if int(left_bgr[0, 0, 0]) > 100 else (False, [])

    monkeypatch.setattr(side_vision, "detect_left_passing_vehicles", fake_left_det)

    # 1) Rolling approach at v=4.0 m/s: MUST NOT release (NO no-stop GO_PED_RED!)
    for _ in range(4):
        v_tl, _ = ctl._tl_logic(img, 4.0, 0.05, None, C.CY, left_bgr=busy_left)
    assert ctl.tl["col"] == "red"
    assert ctl.tl["ped_col"] == "red"
    assert ctl.tl["rtor_state"] == "PAUSE_PED_RED"
    assert ctl.tl["rtor_pause_s"] == 0.0
    assert ctl.dbg_r25["tl_rtor_target_s"] == 1.55
    assert v_tl is not None and len(left_calls) == 0

    # 2) Full stop behind stop line (d=4.5m, v=0.0): runs 0.00 -> 0.95s with 0 left-cam calls;
    #    needs_rtor_left_cam becomes True once rtor_pause_s >= 0.70s!
    ctl.tl["d"] = 5.5
    line_dist["z"] = 5.5
    saw_needs_true = False
    for _ in range(19):  # 0.95s
        v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY, left_bgr=busy_left)
        assert v_tl == 0.0 and ctl.tl["rtor_state"] == "PAUSE_PED_RED"
        if ctl.tl["rtor_pause_s"] >= 0.70:
            assert ctl.needs_rtor_left_cam() is True
            saw_needs_true = True
    assert saw_needs_true and len(left_calls) == 0

    # 3) Crossing 1.00s with busy left cross-traffic -> transitions to HOLD_CROSS_VEH and holds past 1.55s!
    for _ in range(16):  # up to 1.75s
        v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY, left_bgr=busy_left)
        assert v_tl == 0.0
    assert ctl.tl["rtor_state"] == "HOLD_CROSS_VEH"
    assert ctl.needs_rtor_left_cam() is True
    assert len(left_calls) > 0

    # 4) Once left clears -> clear window completes -> releases cleanly with GO_AFTER_PAUSE!
    released = False
    for _ in range(20):
        v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY, left_bgr=clear_left)
        if v_tl is None and ctl.tl["rtor_state"] == "GO_AFTER_PAUSE":
            released = True
            break
    assert released, f"Did not release with GO_AFTER_PAUSE after clear: {ctl.tl}"
    assert ctl.tl["rtor_pause_s"] >= 1.55
    assert ctl.dbg_r25["tl_rtor_target_s"] == 1.55
    # Verify cooldown preserves GO_AFTER_PAUSE telemetry
    v_cd, _ = ctl._tl_logic(img, 2.0, 0.05, None, C.CY)
    assert v_cd is None and ctl.tl["rtor_state"] == "GO_AFTER_PAUSE"


def test_rtor_cross_max_hold_anti_deadlock(fsd_opts, monkeypatch):
    C.OPTS["rtor_cross_max_hold_s"] = 1.0
    ctl = _make_tl_ctl()
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    busy_left = np.full((270, 480, 3), 220, dtype=np.uint8)

    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda _img, _yh, already_active=False: {"color": "red", "box": (300, 40, 18, 42), "Z": 31.0, "score": 0.90, "p_cls": 0.98},
    )
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda _img, _yh: None)
    monkeypatch.setattr(P, "detect_stop_line", lambda _img, _lc, _yh: (290, 5.5))
    monkeypatch.setattr(
        side_vision, "detect_left_passing_vehicles",
        lambda _bgr, conf=None, size="192x320", mode="rtor": (True, [{"box": [290, 120, 70, 50], "dist_est_m": 10.0, "conf": 0.9}]),
    )
    ctl.set_side_frames(left_bgr=busy_left)

    for _ in range(4):
        ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
    # Run past 2.5s + 1.0s max_hold + margin -> anti-deadlock releases to GO_AFTER_3S
    saw_hold = False
    released = False
    for _ in range(100):
        v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
        if ctl.tl["rtor_state"] == "HOLD_CROSS_VEH":
            saw_hold = True
        if v_tl is None and ctl.tl["rtor_state"] == "GO_AFTER_3S":
            released = True
            break
    assert saw_hold and released


def test_rtor_straight_left_never_rtor_and_ped_resets_pause(fsd_opts, monkeypatch):
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda _img, _yh, already_active=False: {"color": "red", "box": (300, 40, 18, 42), "Z": 31.0, "score": 0.90, "p_cls": 0.98},
    )
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda _img, _yh: {"color": "red", "box": (420, 90, 14, 28)})
    monkeypatch.setattr(P, "detect_stop_line", lambda _img, _lc, _yh: (290, 5.5))

    # Straight / Left NEVER RTOR even when ped_tl == red
    for cmd in ("S", "L"):
        ctl = _make_tl_ctl()
        ctl.dbg_r25["wp_cmd"] = cmd
        for _ in range(8):
            v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
        assert ctl.tl["rtor_state"] is None
        assert v_tl == 0.0
        assert ctl.needs_rtor_left_cam() is False

    # Pedestrian stepping onto crosswalk during PAUSE_3S immediately resets pause to HOLD_PED
    ctl = _make_tl_ctl()
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda _img, _yh: None)
    for _ in range(25):
        ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
    assert ctl.tl["rtor_pause_s"] >= 0.8
    ped_stub = types.SimpleNamespace(Z=9.0, Y=0.5, dY=-0.8, misses=0, released=False)
    ctl._prev_ped_info = [(ped_stub, True, 0.0, 3.0)]
    v_tl, _ = ctl._tl_logic(img, 0.0, 0.05, None, C.CY)
    assert ctl.tl["rtor_state"] == "HOLD_PED"
    assert ctl.tl["rtor_pause_s"] == 0.0
    assert v_tl == 0.0


def test_yellow_dilemma_zone_stop_vs_commit_and_new_far_red_reset(fsd_opts, monkeypatch):
    ctl = _make_tl_ctl()
    ctl.dbg_r25["wp_cmd"] = "S"
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda _img, _yh: None)

    # Case A: Close yellow at v=8.0 m/s, d=7.0m -> v^2/(2*2.5)=12.8m > 6.0m -> clean commit (go=True)
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda _img, _yh, already_active=False: {"color": "yellow", "box": (300, 40, 18, 42), "Z": 30.0, "score": 0.90, "p_cls": 0.98},
    )
    monkeypatch.setattr(P, "detect_stop_line", lambda _img, _lc, _yh: (285, 7.0))
    for _ in range(4):
        v_tl, _ = ctl._tl_logic(img, 8.0, 0.05, None, C.CY)
    assert ctl.tl["go"] is True
    assert v_tl is None

    # Now a new far RED signal appears at Z=42m -> stale yellow commit MUST reset and brake!
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda _img, _yh, already_active=False: {"color": "red", "box": (300, 40, 18, 42), "Z": 42.0, "score": 0.90, "p_cls": 0.98},
    )
    monkeypatch.setattr(P, "detect_stop_line", lambda _img, _lc, _yh: (265, 18.0))
    for _ in range(5):
        v_tl, _ = ctl._tl_logic(img, 7.0, 0.05, None, C.CY)
    assert ctl.tl["col"] == "red"
    assert ctl.tl["go"] is False
    assert v_tl is not None and v_tl < 7.5


# ---------------------------------------------------------------------------
# 3. Forensic Right-Turn & Left-Turn Discipline (Hotspots A & B)
# ---------------------------------------------------------------------------

def test_wp_ld_min_fsd_configurable_and_default_preserves_straight_approach(fsd_opts):
    ctl = P.Controller(cruise=8.3)
    # Realistic right-turn waypoint curve (near point already curving right into corner, far point aligning onto exit)
    mu = np.array(
        [
            [1.6, -0.45],
            [3.2, -1.35],
            [4.8, -2.05],
            [6.4, -2.55],
            [8.0, -2.90],
            [9.6, -3.15],
            [11.2, -3.30],
            [12.8, -3.40],
        ],
        dtype=float,
    )
    b = np.full((8, 2), 0.25)

    class _FakeWP:
        has_aux_seg = False
        def __call__(self, img, v, cmd="S", t_stop=0.0):
            return dict(mu=mu, b=b, lat=None, aux_seg=None, ms=1.0)

    ctl._wp = _FakeWP()
    ctl._wp_k, ctl._wp_last, ctl._wp_tstop = 0, None, 0.0
    C.OPTS["wp_head_every"] = 1
    img = np.zeros((360, 640, 3), dtype=np.uint8)

    # Default wp_ld_min_fsd=3.5 matches standard pure pursuit at low speed (never looks prematurely around corners!)
    st_default = ctl._wp_head_step(img, 1.0, 0.05, {}, 0.8)
    C.OPTS["wp_ld_min_fsd"] = 5.0
    st_ld5 = ctl._wp_head_step(img, 1.0, 0.05, {}, 0.8)
    st_ld5_v4 = ctl._wp_head_step(img, 4.0, 0.05, {}, 0.8)
    assert st_ld5 == pytest.approx(st_ld5_v4, abs=1e-4)
    assert abs(st_default) != abs(st_ld5)


def test_rtor_red_r_prestop_and_pullout_prevent_precrank_and_never_clamp_midturn(fsd_opts):
    ctl = P.Controller(cruise=8.3)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    ctl.dbg_r25 = dict(wp_cmd="R", nh_on=0)
    ctl._wp_last = dict(
        steer=-0.429, lat=dict(e=0.0, psi=0.0, sd_e=0.05, W=3.5),
        d8_aux=3.2, d10_aux=3.5, driv_mask=None, aux_seg=None,
    )
    ctl.tl = dict(col="red", d=3.5, go=False)
    ctl.steer_prev = 0.0

    # Replaying tl_id=17 s=661..666 stopping at red with raw wp_st = -0.429 -> capped >= -0.08!
    st_stop, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 1.2, 0.05, -0.429)
    assert st_stop >= -0.081, f"Pre-stop right turn pre-cranked: {st_stop}"

    # Launch after RTOR release: first 2.0m pull-out caps wp_st >= -0.15
    ctl.tl = dict(col=None, d=None, go=False)
    ctl._tl_red_r_launch_odo = ctl.odo
    ctl.steer_prev = -0.08
    st_pull, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 1.8, 0.05, -0.42)
    assert st_pull >= -0.151, f"Pull-out right turn over-cranked: {st_pull}"

    # CRITICAL CARLA REPLAY (v16_cn s=1544..1568): Mid-turn (wp_in_turn=True, td=-25 deg, v=3.7 m/s)
    # seeing the NEXT intersection's red light 25m ahead MUST NEVER clamp steering to -0.05!
    ctl.odo += 4.0
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=-25.0, transitions=0, leg=0)
    ctl.tl = dict(col="red", d=25.0, go=False)
    ctl.steer_prev = -0.32
    st_midturn, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 3.7, 0.05, -0.38)
    assert st_midturn <= -0.32, f"Downstream red light clamped active right turn mid-corner: {st_midturn}"


def test_right_turn_tight_release_midfloor_and_post90_unwind(fsd_opts):
    img = np.zeros((360, 640, 3), dtype=np.uint8)

    def _run_case(td, wp_st, tight=False, steer_prev=-0.10, d10=6.0):
        ctl = P.Controller(cruise=8.3)
        ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=td, transitions=0, leg=0)
        ctl.dbg_r25 = dict(wp_cmd="R", nh_on=1)
        ctl._wp_last = dict(steer=wp_st, lat=None, d8_aux=d10, d10_aux=d10, driv_mask=None, aux_seg=None)
        ctl._wp_rturn_tight = tight
        ctl.steer_prev = steer_prev
        st, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 4.0, 0.05, wp_st)
        return st

    # 1) Pre-turn lane shift at td = -18 deg (s=670..678) MUST NOT be forced down to -0.14
    st_pre = _run_case(td=-18.0, wp_st=-0.04, tight=False, steer_prev=-0.04)
    assert st_pre > -0.06, f"Pre-turn shift at -18 deg was forced too tight: {st_pre}"

    # 2) _wp_rturn_tight releases after -56 deg (at -58 deg, wp_st=-0.18 is NOT forced to -0.34!)
    st_rel = _run_case(td=-58.0, wp_st=-0.18, tight=True, steer_prev=-0.18)
    assert st_rel > -0.20, f"Tight right-turn floor stayed stuck past -56 deg: {st_rel}"

    # 3) CARLA REPLAY (v16_clear s=696, td=-73 deg, yaw=-168 deg): premature leftward branch-flip (+0.08)
    #    MUST BE BLOCKED (<= 0.0 while td > -84 deg, <= 0.03 after -84 deg) so bus never overshoots into oncoming lane!
    st_mid_block = _run_case(td=-73.0, wp_st=0.08, tight=False, steer_prev=0.0)
    st_late_cap = _run_case(td=-86.0, wp_st=0.08, tight=False, steer_prev=0.0)
    assert st_mid_block <= 0.001, f"Premature left flip at -73 deg leaked: {st_mid_block}"
    assert st_late_cap <= 0.031, f"Late left flip at -86 deg exceeded 0.03 cap: {st_late_cap}"

    # 4) Post-90-deg weak tail-drift unwind: td=-88 deg with weak wp_st=-0.10 damps toward 0,
    #    while continuing 118-deg curve (wp_st=-0.30) is NOT damped!
    st_tail = _run_case(td=-88.0, wp_st=-0.10, tight=False, steer_prev=-0.04)
    st_118 = _run_case(td=-88.0, wp_st=-0.30, tight=False, steer_prev=-0.28)
    assert st_tail > -0.05, f"Post-90 weak tail drift was not damped: {st_tail}"
    assert st_118 < -0.29, f"Continuing 118-deg curve must not be damped: {st_118}"

    # 5) CARLA REPLAY (val3/val4 clear_rs s=697.4 -> 705m): R -> L transition exiting early at td=-76 deg
    #    applies gentle -0.06 rad completion taper for 4m, holds <= 0.0 for 8m, then resumes L cleanly!
    ctl_rl = P.Controller(cruise=8.3)
    ctl_rl.odo = 697.0
    ctl_rl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=-76.0, transitions=0, leg=0)
    ctl_rl.dbg_r25 = dict(wp_cmd="R", nh_on=1)
    ctl_rl._wp_last = dict(
        steer=-0.03, lat=dict(e=0.0, psi=0.0, sd_e=0.05, W=3.5),
        d8_aux=7.5, d10_aux=7.95, driv_mask=None, aux_seg=None,
    )
    lateral_guard.compute_wp_active_steer(ctl_rl, img, 4.4, 0.05, -0.03)
    # Next tick pops R -> L with tl_prestop red light ahead and raw wp_st = +0.18 -> finishes alignment (-0.06)!
    ctl_rl.odo = 698.0
    ctl_rl.wp_nav = types.SimpleNamespace(_in_jx=False, _turn_deg=0.0, transitions=1, leg=0)
    ctl_rl.dbg_r25 = dict(wp_cmd="L", nh_on=1)
    ctl_rl.tl = dict(col="red", d=15.0, go=False)
    ctl_rl.steer_prev = -0.03
    st_rl, _, _ = lateral_guard.compute_wp_active_steer(ctl_rl, img, 4.4, 0.05, 0.18)
    assert -0.065 <= st_rl <= -0.02, f"R->L early exit did not finish alignment: {st_rl}"
    # Between 4m..8m: holds non-left <= 0.0
    ctl_rl.odo = 702.5
    ctl_rl.steer_prev = 0.0
    st_mid, _, _ = lateral_guard.compute_wp_active_steer(ctl_rl, img, 4.4, 0.05, 0.18)
    assert st_mid <= 0.001, f"R->L settle window leaked left steer: {st_mid}"
    # After 8.5m straight settle, normal L pre-stop/turn steering resumes cleanly
    ctl_rl.odo = 707.0
    ctl_rl.steer_prev = 0.0
    st_after, _, _ = lateral_guard.compute_wp_active_steer(ctl_rl, img, 4.4, 0.05, 0.18)
    assert st_after > 0.03


def test_progressive_wide_boulevard_left_turn_envelope(fsd_opts):
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    ctl = P.Controller(cruise=8.3)
    ctl._wp_yel_wide_odo = 0.0
    ctl.odo = 30.0
    ctl.dbg_r25 = dict(wp_cmd="L", nh_on=1)
    ctl._wp_last = dict(steer=0.40, lat=None, d8_aux=5.0, d10_aux=5.5, driv_mask=None, aux_seg=None)

    # Turn entry (td=10 deg): capped near 0.30 (prevents s=1296 inside median cut)
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=10.0, transitions=0, leg=0)
    ctl.steer_prev = 0.30
    st_entry, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 4.0, 0.05, 0.40)
    assert st_entry <= 0.305

    # Turn apex (td=44 deg): opens smoothly to 0.37 (prevents s=596 wide -2.08m exit)
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=44.0, transitions=0, leg=0)
    ctl.steer_prev = 0.36
    st_apex, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 4.0, 0.05, 0.40)
    assert st_apex >= 0.365


def test_wide_jx_left_turn_aux_seg_width_latch_no_rain_night_cut(fsd_opts):
    """CARLA REPLAY (midrainnight_rs s=1150..1174 -> stop7 odo drift):
    1) Wide multi-lane intersection (d10_aux=7.95m >= 6.5m) with NO prior yellow line (rain/night) MUST
       engage the progressive 0.30 -> 0.37 left-turn envelope (capping early +0.385 cut to <= 0.305) and
       stay latched when d10_aux narrows to 0.5m entering the exit lane, resetting cleanly after turn end.
    2) Tight 2-lane T-junction (d10_aux=3.9m < 6.5m, no yellow) MUST remain completely uncapped (>= 0.38)."""
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    ctl = P.Controller(cruise=8.3)
    ctl.odo = 1155.0
    ctl.dbg_r25 = dict(wp_cmd="L", nh_on=1)

    # 1a) Rain-night wide 4-lane intersection entry (td=4 deg, d10_aux=7.95m, NO yel_wide_turn): latches & caps <= 0.305!
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=4.0, transitions=0, leg=0)
    ctl._wp_last = dict(steer=0.385, lat=None, d8_aux=7.0, d10_aux=7.95, driv_mask=None, aux_seg=None)
    ctl.steer_prev = 0.29
    st_entry, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 3.6, 0.05, 0.385)
    assert ctl._wp_wide_jx_l is True
    assert st_entry <= 0.305, f"Wide intersection rain-night left entry not capped: {st_entry}"

    # Still capped at td=19 deg inside the same latched wide turn
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=19.0, transitions=0, leg=0)
    ctl.steer_prev = 0.29
    st_mid_w, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 3.6, 0.05, 0.385)
    assert st_mid_w <= 0.305

    # 1b) Exit-lane narrowing (td=42 deg, d10_aux drops to 0.5m): latch holds smooth 0.37 cap (zero jump!)
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=42.0, transitions=0, leg=0)
    ctl._wp_last = dict(steer=0.40, lat=None, d8_aux=0.5, d10_aux=0.5, driv_mask=None, aux_seg=None)
    ctl.steer_prev = 0.35
    st_exit, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 3.7, 0.05, 0.40)
    assert ctl._wp_wide_jx_l is True
    assert 0.36 <= st_exit <= 0.375, f"Latched wide-jx apex cap deviated: {st_exit}"

    # 1c) Straight segment after turn completes: latch resets to False
    ctl.wp_nav = types.SimpleNamespace(_in_jx=False, _turn_deg=0.0, transitions=1, leg=0)
    ctl.dbg_r25 = dict(wp_cmd="S", nh_on=0)
    ctl._wp_last = dict(steer=0.0, lat=None, d8_aux=2.0, d10_aux=2.0, driv_mask=None, aux_seg=None)
    lateral_guard.compute_wp_active_steer(ctl, img, 5.0, 0.05, 0.0)
    assert ctl._wp_wide_jx_l is False

    # 2) Tight 2-lane T-junction (L_s275 replay: d10_aux=3.9m at entry td=4 deg, then cross-street opens d10=7.95m
    #    mid-turn at td=18 deg): MUST NOT latch wide_jx_left and stays 100% uncapped (>= 0.38)!
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=4.0, transitions=1, leg=0)
    ctl.dbg_r25 = dict(wp_cmd="L", nh_on=1)
    ctl._wp_last = dict(steer=0.39, lat=None, d8_aux=3.9, d10_aux=3.9, driv_mask=None, aux_seg=None)
    ctl.steer_prev = 0.36
    st_tight0, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 4.0, 0.05, 0.39)
    assert ctl._wp_wide_jx_l is False and st_tight0 >= 0.38
    ctl.wp_nav = types.SimpleNamespace(_in_jx=True, _turn_deg=18.0, transitions=1, leg=0)
    ctl._wp_last = dict(steer=0.39, lat=None, d8_aux=7.0, d10_aux=7.95, driv_mask=None, aux_seg=None)
    ctl.steer_prev = 0.36
    st_tight, _, _ = lateral_guard.compute_wp_active_steer(ctl, img, 4.0, 0.05, 0.39)
    assert ctl._wp_wide_jx_l is False
    assert st_tight >= 0.38, f"Tight 2-lane T-junction left turn was wrongly capped mid-turn: {st_tight}"


def test_unified_aux_corridor_guard_inequality_bounds(fsd_opts):
    ctl = P.Controller(cruise=8.3)
    # Synthetic drivable mask: road on left/center (cols 140..420), non-drivable curb on right (cols >= 420)
    driv = np.zeros((C.IMG_H, C.IMG_W), dtype=bool)
    driv[180:, 140:420] = True
    wp_last = dict(driv_mask=driv, d8_aux=1.35, d10_aux=1.40)

    # Rightward plunge toward curb (target_st=-0.12) while yellow line is at y8=2.2m -> projected leftward >= 0.0!
    st_proj = lateral_guard.aux_corridor_guard(
        ctl, -0.12, wp_last, in_jx=False, wp_in_turn=False, v=5.0, yl={"y8": 2.2}, lh_sd=0.06, wp_cmd="S"
    )
    assert st_proj > -0.05
    assert ctl.dbg_r25["aux_guard"] == 1

    # Leftward curb escape (+0.10) under high glare uncertainty MUST NEVER be dampened!
    st_esc = lateral_guard.aux_corridor_guard(
        ctl, 0.10, wp_last, in_jx=False, wp_in_turn=False, v=5.0, yl={"y8": 2.4}, lh_sd=0.22, wp_cmd="S"
    )
    assert st_esc == pytest.approx(0.10)


def test_aux_corridor_guard_left_curve_parked_mustang_clearance(fsd_opts):
    """CARLA REPLAY (HardRainNoon & MidRainyNight NE curve s=1047..1058m parked Mustang):
    1) Left curve (target_st=+0.130) with parked obstacle blocking right edge of curved corridor (f_cmd < 0.86)
       MUST nudge smoothly leftward (+dk within +0.075 rad, aux_guard=4) to clear the obstacle.
    2) Respects yellow centerline k_ub bound (never crosses left of yellow line).
    3) Left-edge obstacle (right edge open) MUST NEVER push further left (aux_guard=0).
    4) Clean curved road (f_cmd >= 0.90) MUST stay 100% untouched (aux_guard=0)."""
    from road_vision.perception import distance as D
    import math

    k_road = math.tan(0.130) / C.WHEELBASE

    def _build_curved_mask(y_lo_fn, y_hi_fn):
        m = np.zeros((C.IMG_H, C.IMG_W), dtype=bool)
        for X in np.linspace(4.0, 14.0, 120):
            yc = 0.5 * k_road * X * X
            y_lo = yc + y_lo_fn(X)
            y_hi = yc + y_hi_fn(X)
            ys = np.linspace(y_lo, y_hi, 80)
            u, v = D.ground_to_pixel(np.full_like(ys, X), ys)
            ui = np.round(u).astype(int)
            vi = np.round(v).astype(int)
            ok = (ui >= 0) & (ui < C.IMG_W) & (vi >= 0) & (vi < C.IMG_H)
            m[vi[ok], ui[ok]] = True
        return m

    ctl = P.Controller(cruise=8.3)

    # 1) Parked Mustang encroaching into outer-right edge at X=7..13m (y_lo=-0.50m instead of -1.7m)
    driv_mustang = _build_curved_mask(lambda X: -0.50 if X >= 6.5 else -1.60, lambda X: 3.0)
    wp_m = dict(driv_mask=driv_mustang, d8_aux=None, d10_aux=None)
    st_m = lateral_guard.aux_corridor_guard(
        ctl, 0.130, wp_m, in_jx=False, wp_in_turn=False, v=4.2, yl=None, lh_sd=0.04, wp_cmd="S"
    )
    assert ctl.dbg_r25["aux_guard"] == 4
    assert 0.150 <= st_m <= 0.206, f"Mustang curve clearance nudge out of expected smooth range: {st_m}"

    # 2) Tight yellow centerline on left restricts k_ub -> must never violate k <= k_ub
    st_yl = lateral_guard.aux_corridor_guard(
        ctl, 0.130, wp_m, in_jx=False, wp_in_turn=False, v=4.2, yl={"y8": 2.40}, lh_sd=0.04, wp_cmd="S"
    )
    k_ub = (2.40 - 0.15 - C.BUS_HALF_W) / 32.0
    assert math.tan(st_yl) / C.WHEELBASE <= max(k_ub, k_road) + 1e-6

    # 3) Left-edge obstacle (right side wide open): NEVER pushes left!
    driv_left_blk = _build_curved_mask(lambda X: -2.5, lambda X: 0.45 if X >= 6.5 else 1.8)
    wp_l = dict(driv_mask=driv_left_blk, d8_aux=2.5, d10_aux=2.5)
    st_l = lateral_guard.aux_corridor_guard(
        ctl, 0.130, wp_l, in_jx=False, wp_in_turn=False, v=4.2, yl=None, lh_sd=0.04, wp_cmd="S"
    )
    assert st_l == pytest.approx(0.130)
    assert ctl.dbg_r25["aux_guard"] == 0

    # 4) Clean normal left curve (f_cmd ~ 1.0): 100% untouched!
    driv_clean = _build_curved_mask(lambda X: -1.8, lambda X: 2.5)
    wp_c = dict(driv_mask=driv_clean, d8_aux=0.95, d10_aux=0.20)
    st_c = lateral_guard.aux_corridor_guard(
        ctl, 0.130, wp_c, in_jx=False, wp_in_turn=False, v=4.2, yl=None, lh_sd=0.04, wp_cmd="S"
    )
    assert st_c == pytest.approx(0.130)
    assert ctl.dbg_r25["aux_guard"] == 0


# ---------------------------------------------------------------------------
# 4. Zero pre_stop_ped_aeb & Zero unnecessary_brakes + S1/S2/S3 Safety Margins
# ---------------------------------------------------------------------------

def _make_ped(Z, Y, dY, hist_ys, dt=0.05, hits=12, misses=0):
    t = types.SimpleNamespace(
        Z=float(Z), Y=float(Y), dY=float(dY), hits=hits, misses=misses,
        box=(300, 180, 20, 60), green=0.0, appr_n=0, last_hit=None, released=False,
    )
    t._y_disp_hist = deque((i * dt, float(y)) for i, y in enumerate(hist_ys))
    return t


def test_pre_stop_waiting_passengers_no_false_aeb_replay(fsd_opts):
    ctl = P.Controller(cruise=8.3)
    img = np.zeros((360, 640, 3), dtype=np.uint8)

    # Replay 1: clearnight_rs stop7 (waiting passenger at -4.65m with transient Kalman dY=+2.08!)
    t_cn = _make_ped(Z=7.6, Y=-4.56, dY=2.08, hist_ys=[-4.81, -4.75, -4.68, -4.62, -4.55, -4.50, -4.56])
    ctl.peds.confirmed = lambda: [t_cn]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.14, 0.05, True, 0.65, cand)
    assert info[0][1] is False and a_ped is None and "ped" not in cand

    # Replay 2: midrain_rs stop9 (waiting passenger at -4.79m with transient Kalman dY=+2.91!)
    t_mr = _make_ped(Z=8.2, Y=-4.79, dY=2.91, hist_ys=[-4.95, -4.99, -4.96, -4.90, -4.85, -4.82, -4.79])
    ctl.peds.confirmed = lambda: [t_mr]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.60, 0.05, True, 0.35, cand)
    assert info[0][1] is False and a_ped is None and "ped" not in cand

    # Replay 3: hardrain_rs stop5 (stationary curbside waiting passenger at Y=-3.36m, noisy dY=+0.74 -> +0.08)
    t_hr = _make_ped(Z=10.1, Y=-3.36, dY=0.74, hist_ys=[-3.40, -3.38, -3.39, -3.35, -3.37, -3.34, -3.36])
    ctl.peds.confirmed = lambda: [t_hr]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.94, 0.05, True, 0.30, cand)
    assert info[0][1] is False and a_ped is None and "ped" not in cand

    # Replay 4: val4_clear stop9 (early det_center swing gave initial disp, then stationary -4.71 -> -4.67!)
    t_s9 = _make_ped(
        Z=7.0, Y=-4.67, dY=1.70,
        hist_ys=[-5.40, -5.20, -5.00, -4.85, -4.75, -4.71, -4.70, -4.69, -4.69, -4.68, -4.68, -4.67],
    )
    t_s9.appr_n = 5
    ctl.peds.confirmed = lambda: [t_s9]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.36, 0.05, True, 0.0, cand)
    assert info[0][1] is False and a_ped is None and "ped" not in cand

    # Replay 5: stop4 curved left-turn approach across all 6 weathers (s=495..499m, steer=+0.115,
    #           Y=-4.63m & -5.62m with curved lane-frame fake dY=+3.36 m/s!)
    ctl.steer_prev = 0.115
    for y_cur, hist_c in [
        (-4.63, [-6.00, -5.75, -5.50, -5.25, -5.05, -4.90, -4.75, -4.63]),
        (-5.62, [-6.80, -6.60, -6.40, -6.20, -6.00, -5.85, -5.72, -5.62]),
    ]:
        t_s4 = _make_ped(Z=8.3, Y=y_cur, dY=3.36, hist_ys=hist_c)
        t_s4.appr_n = 5
        ctl.peds.confirmed = lambda t=t_s4: [t]
        cand = {"cruise": 8.3}
        a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.4, 0.05, True, 0.25, cand)
        assert info[0][1] is False and a_ped is None and "ped" not in cand

    # Replay 6: midrain_rs stop4 outer-pad stationary ghost (Y=-1.77m, dY=0.21->0.00, hits=5, _real_hits=3)
    ctl.steer_prev = 0.136
    t_pad = _make_ped(Z=6.5, Y=-1.77, dY=0.21, hist_ys=[-1.79, -1.78, -1.78, -1.77, -1.77], hits=5, misses=0)
    t_pad._real_hits = 3
    ctl.peds.confirmed = lambda: [t_pad]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 2.8, 0.05, True, 0.15, cand)
    assert info[0][1] is False and a_ped is None and "ped" not in cand

    # Once vanished for misses=3 in plain view (Z=5.9m > BLIND_Z+0.5): released permanently (no s=501.5 stutter!)
    t_pad.Z, t_pad.Y, t_pad.dY, t_pad.misses = 5.9, -1.75, 0.05, 3
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 2.6, 0.05, True, 0.15, cand)
    assert t_pad.released is True and info[0][1] is False and a_ped is None

    # Safety invariant 1: stationary pedestrian INSIDE core bus corridor (|Y|=1.35m < 1.50m) MUST FULL-AEB!
    t_core = _make_ped(Z=6.5, Y=-1.35, dY=0.0, hist_ys=[-1.35] * 6, hits=5, misses=0)
    t_core._real_hits = 3
    ctl.peds.confirmed = lambda: [t_core]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 3.5, 0.05, True, 0.15, cand)
    assert info[0][1] is True and "ped" in cand and a_ped is not None and a_ped < -2.0

    # Safety invariant 2: actively crossing pedestrian in outer pad band (Y=-1.75m, dY=+1.40) MUST FULL-AEB!
    t_cross = _make_ped(Z=7.5, Y=-1.75, dY=1.40, hist_ys=[-2.45, -2.31, -2.17, -2.03, -1.89, -1.75], hits=5, misses=0)
    t_cross._real_hits = 3
    ctl.peds.confirmed = lambda: [t_cross]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.0, 0.05, True, 0.15, cand)
    assert info[0][1] is True and "ped" in cand and a_ped is not None and a_ped < -2.0


def test_real_s1_s2_s3_crossing_pedestrians_preserve_full_aeb_safety(fsd_opts):
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    # S1: Y=-3.5 -> -2.2m at 1.65 m/s (Z=11.0m, v=6.5 m/s)
    # S2: Y=-3.3 -> -2.0m at 1.75 m/s (Z=10.5m, v=6.5 m/s)
    # S3: Y=-2.75 -> -1.4m at 1.55 m/s (Z=9.5m, v=5.5 m/s)
    scenarios = [
        ("S1", 11.0, -2.20, 1.65, [-3.40, -3.22, -3.05, -2.88, -2.70, -2.53, -2.36, -2.20], 6.5),
        ("S2", 10.5, -2.00, 1.75, [-3.25, -3.07, -2.90, -2.72, -2.54, -2.36, -2.18, -2.00], 6.5),
        ("S3", 9.5, -1.40, 1.55, [-2.65, -2.48, -2.30, -2.12, -1.94, -1.76, -1.58, -1.40], 5.5),
    ]
    for name, z, y, dy, hist_ys, v in scenarios:
        ctl = P.Controller(cruise=8.3)
        t_real = _make_ped(Z=z, Y=y, dY=dy, hist_ys=hist_ys)
        t_real.appr_n = 3
        ctl.peds.confirmed = lambda tr=t_real: [tr]
        cand = {"cruise": 8.3}
        a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, v, 0.05, True, 0.30, cand)
        assert info[0][1] is True, f"{name} real crossing pedestrian MUST trigger conflict!"
        assert "ped" in cand and cand["ped"] < v, f"{name} MUST reduce speed target!"
        assert a_ped is not None and a_ped <= -2.5, f"{name} MUST trigger emergency AEB!"


def test_single_yolo_frame_ped_ghost_purged_quickly(fsd_opts):
    ctl = P.Controller(cruise=8.3)
    img = np.zeros((360, 640, 3), dtype=np.uint8)

    # Replay midrainnight_rs s=1581: hits=2 (1 YOLO frame duplicated by det_every=2), then misses=3 in plain view!
    t_ghost = _make_ped(Z=8.7, Y=-1.29, dY=-0.01, hist_ys=[-1.29, -1.29], hits=2, misses=3)
    ctl.peds.confirmed = lambda: [t_ghost]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.34, 0.05, True, 0.70, cand)
    assert info[0][1] is False and t_ghost.released is True and a_ped is None

    # Genuine confirmed pedestrian (hits=5, misses=3) MUST NOT be purged!
    t_real = _make_ped(Z=8.7, Y=-1.29, dY=-0.01, hist_ys=[-1.4, -1.35, -1.3, -1.29], hits=5, misses=3)
    ctl.peds.confirmed = lambda: [t_real]
    cand = {"cruise": 8.3}
    a_ped, info = longitudinal_acc.evaluate_pedestrians(ctl, img, 4.34, 0.05, True, 0.70, cand)
    assert info[0][1] is True and "ped" in cand


def test_green_launch_standstill_no_false_lead_unb_and_sharp_turn_sweep_filter(fsd_opts):
    # Replay clear_rs s=1577: standing at v=0.00 just released from red hold (_accel_prev=-1.25),
    # lead car is 12m ahead moving away -> positive a_acc -> MUST NOT emit brake_src='lead'!
    ctl = P.Controller(cruise=8.3)
    ctl._accel_prev = -1.25
    ctl.t_run = 457.0
    distant_lead = types.SimpleNamespace(id=1, Z=12.0, dZ=1.0, hits=10, box=(290, 180, 60, 45))
    accel, src, _, a_acc, _, bsrc = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl, v=0.0, dt=0.05, cand={"cruise": 8.3}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=distant_lead, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert a_acc > 0.0
    assert accel > -0.20, f"Standstill brake did not cleanly release on launch: {accel}"
    assert bsrc is None, f"False brake_src='{bsrc}' emitted on positive ACC launch!"

    # Close stopped lead right in front (gap=5.5m) MUST still hold cleanly at -1.25 with brake_src='lead'
    ctl2 = P.Controller(cruise=8.3)
    ctl2._accel_prev = -1.25
    close_lead = types.SimpleNamespace(id=2, Z=5.5, dZ=0.0, hits=10, box=(280, 210, 90, 70))
    accel2, src2, _, _, _, bsrc2 = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl2, v=0.0, dt=0.05, cand={"cruise": 8.3}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=close_lead, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert accel2 == -1.25 and bsrc2 == "lead"

    # Replay hardrain_rs s=1555: sharp turn (|steer|=0.344), far new roadside lead (Z=15m, hits=4, real_hits=1)
    ctl3 = P.Controller(cruise=8.3)
    ctl3.steer_prev = -0.344
    ctl3._lead_real_hits = 1
    ctl3._accel_prev = 0.0
    sweep_lead = types.SimpleNamespace(id=3, Z=15.0, dZ=-3.5, hits=4, box=(310, 165, 45, 35))
    _, _, _, a_acc3, _, bsrc3 = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl3, v=4.07, dt=0.05, cand={"cruise": 8.3, "wp_curve": 4.2}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=sweep_lead, adapt_risk=0.35, v_cw_eff=6.5,
    )
    assert a_acc3 is None and bsrc3 is None

    # Close in-turn vehicle (Z=8.0m) MUST trigger emergency braking immediately even on 1st real YOLO hit!
    close_turn_lead = types.SimpleNamespace(id=4, Z=8.0, dZ=-3.5, hits=3, box=(290, 185, 70, 55))
    accel4, _, _, a_acc4, _, bsrc4 = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl3, v=4.07, dt=0.05, cand={"cruise": 8.3, "wp_curve": 4.2}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=close_turn_lead, adapt_risk=0.35, v_cw_eff=6.5,
    )
    assert a_acc4 is not None and a_acc4 < -2.0 and accel4 < -2.0 and bsrc4 == "lead"


def test_adaptive_wx_post_aeb_drag_clamped(fsd_opts):
    ctl = P.Controller(cruise=8.3)
    ctl._accel_prev = -5.69
    ctl.t_run = 344.70
    accel, src, _, _, _, bsrc = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl, v=3.5, dt=0.05, cand={"cruise": 8.3, "adaptive_wx": 6.8}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.75, v_cw_eff=6.5,
    )
    assert src == "adaptive_wx"
    assert accel >= -0.42
    assert bsrc is None


# ---------------------------------------------------------------------------
# 5. Stop-Docking Polymorphic Side-Camera Input & DwellSideMonitor
# ---------------------------------------------------------------------------

def test_parse_side_input_polymorphic_and_dwell_side_monitor_integration(monkeypatch):
    arr = np.zeros((10, 10, 3), dtype=np.uint8)
    l_img = np.ones((10, 10, 3), dtype=np.uint8)
    r_img = np.full((10, 10, 3), 2, dtype=np.uint8)

    assert stop_dock.parse_side_input(None) == (None, None, None)
    assert stop_dock.parse_side_input(arr) == (arr, None, None)
    assert stop_dock.parse_side_input({"mirror": arr, "left": l_img, "right": r_img}) == (arr, l_img, r_img)
    assert stop_dock.parse_side_input({"left_bgr": l_img, "door": r_img}) == (None, l_img, r_img)

    # Verify stopgo_depart integrates DwellSideMonitor when right/left frames are provided
    ctl = P.Controller(cruise=8.3, commands=("stop_at_next_bus_stop", "depart_when_boarded"))
    ctl.state = "STOPPED"
    ctl.t_stopped = 3.5
    monkeypatch.setattr(side_vision, "detect_door_passengers", lambda _bgr, **kw: (True, [{"box": [100, 150, 40, 90]}]))
    monkeypatch.setattr(side_vision, "detect_left_passing_vehicles", lambda _bgr, **kw: (False, []))
    stop_dock.stopgo_depart(ctl, 0.05, side={"left": l_img, "right": r_img})
    assert ctl.state == "STOPPED", "Boarding passenger detected by right-wide camera must hold departure"
    assert ctl.dbg["side_vision"]["veto_reason"] == "door_pax"


def test_controller_step_end_to_end_rtor_left_cam_and_telemetry(fsd_opts, monkeypatch):
    """End-to-end Controller.step(img, v, dt, side=...) wiring for RTOR HOLD_CROSS_VEH & dbg['rtor_cross_boxes']."""
    C.OPTS["wp_head"] = "off"  # avoid ONNX model load in pure unit test; supply dbg_r25 wp_cmd via tl_fsm
    ctl = P.Controller(cruise=8.3)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    busy_left = np.full((270, 480, 3), 210, dtype=np.uint8)

    monkeypatch.setattr(dl_detector, "detect_all", lambda _img, _c, _yh, _fs: ([], [], []))
    monkeypatch.setattr(dl_detector, "viz_all", lambda _img, _c, _yh: [])
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda _img, _yh, already_active=False: {"color": "red", "box": (300, 40, 18, 42), "Z": 31.0, "score": 0.90, "p_cls": 0.98},
    )
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda _img, _yh: None)
    monkeypatch.setattr(P, "detect_stop_line", lambda _img, _lc, _yh: (290, 5.5))
    monkeypatch.setattr(
        side_vision, "detect_left_passing_vehicles",
        lambda _bgr, conf=None, size="192x320", mode="rtor": (True, [{"box": [295, 125, 68, 52], "dist_est_m": 10.5, "conf": 0.85}]),
    )
    # Force wp_cmd='R' inside step by injecting right before _tl_logic via monkeypatched _wp_head_step
    orig_wp = ctl._wp_head_step

    def _stub_wp(im, v, dt, prev_dbg, conf):
        ctl.dbg_r25["wp_cmd"] = "R"
        return orig_wp(im, v, dt, prev_dbg, conf)

    monkeypatch.setattr(ctl, "_wp_head_step", _stub_wp)

    # First 4 steps lock red light and start PAUSE_3S; pre-advance pause to 2.48s then step with side={'left': busy_left}
    for _ in range(4):
        ctl.step(img, 0.0, dt=0.05)
    assert ctl.tl["col"] == "red"
    ctl.tl["rtor_pause_s"] = 2.48
    steer, accel = ctl.step(img, 0.0, dt=0.05, side={"left": busy_left})
    assert np.isfinite(steer) and accel <= -1.25
    assert ctl.dbg["tl"]["rtor_state"] == "HOLD_CROSS_VEH"
    assert len(ctl.dbg["rtor_cross_boxes"]) == 1
    assert ctl.dbg["tl"]["cross_veh_count"] == 1
    assert ctl.dbg_r25["tl_rtor_cross_n"] == 1


def test_v17_smooth_coast_corner_speed_and_straight_lat_precision(fsd_opts):
    """v17 Tesla FSD v15 upgrades:
    1. Low-speed gentle TL/cruise decel coasts cleanly (accel == 0.0 -> zero PhysX wheel-lock snap) while
       close TL (d <= 1.5m) and emergency ped/lead AEB preserve 100% full braking!
    2. Open-corner speed caps support natural >= 17.5 km/h flow on clear weather while adapting safely in rain/night.
    3. Straight wp_lat_assist engages cleanly below 0.20m (e.g. e=+0.15m) with glare/right-curb safety intact."""
    ctl = P.Controller(cruise=8.33)
    ctl._accel_prev = 0.0
    ctl.tl = dict(col="red", d=5.0, go=False)
    # 1a) Gentle TL coast-to-rest at v=1.1 m/s with 4.0m to stop line (> 0.72*v^2+0.15) -> coasts cleanly (accel == 0.0)!
    accel_coast, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl, v=1.1, dt=0.05, cand={"cruise": 8.33, "tl": 0.9}, a_ff=-0.30, a_tl=-0.30,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert accel_coast == pytest.approx(0.0)

    # 1b) Red TL re-accel block at v=0.55 m/s (fixes HRN t=326.20 re-accel into red line!) -> stays coasting 0.0!
    ctl.tl = dict(col="red", d=2.2, go=False)
    ctl._accel_prev = 0.0
    accel_noreacc, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl, v=0.55, dt=0.05, cand={"cruise": 8.33, "tl": 1.6}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert accel_noreacc == pytest.approx(0.0)

    # 1c) Close red stop line (d=1.2m -> d_rem=0.2m <= 0.72*v^2+0.15) -> MUST brake cleanly (no overshoot!)
    ctl.tl = dict(col="red", d=1.2, go=False)
    ctl._accel_prev = -0.35
    accel_close, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl, v=1.1, dt=0.05, cand={"cruise": 8.33, "tl": 0.4}, a_ff=-0.55, a_tl=-0.55,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert accel_close < -0.30

    # 2) Curvature-tiered cornering speed caps: moderate curve >= 5.5 m/s (20 km/h) clear, sharp 90-deg turn <= 4.3 m/s!
    ctl_c = P.Controller(cruise=8.33)
    ctl_c._kap_ema = 0.05
    cand_mod_clr, cand_mod_rn, cand_sharp = {"cruise": 8.33}, {"cruise": 8.33}, {"cruise": 8.33}
    longitudinal_acc.compute_curve_speed_caps(ctl_c, 0.22, cand_mod_clr, None, None, adapt_risk=0.0)
    ctl_c._kap_ema = 0.05
    longitudinal_acc.compute_curve_speed_caps(ctl_c, 0.22, cand_mod_rn, None, None, adapt_risk=0.80)
    ctl_c._kap_ema = 0.11
    longitudinal_acc.compute_curve_speed_caps(ctl_c, 0.37, cand_sharp, None, None, adapt_risk=0.0)
    assert cand_mod_clr["wp_curve"] >= 5.50
    assert cand_mod_rn["wp_curve"] <= cand_mod_clr["wp_curve"] - 0.55
    assert cand_sharp["wp_curve"] <= 4.30

    # 3) Straight EMA-filtered wp_lat_assist engages cleanly at e=+0.20m (smoothly, zero oscillation!)
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    ctl_l = P.Controller(cruise=8.33)
    ctl_l.dbg_r25 = dict(wp_cmd="S", nh_on=0)
    ctl_l.steer_prev = 0.0
    ctl_l._wp_last = dict(
        steer=0.0, lat=dict(e=0.20, psi=0.01, sd_e=0.04, W=3.5),
        d8_aux=2.4, d10_aux=2.4, driv_mask=None, aux_seg=None,
    )
    st_lat, _, _ = lateral_guard.compute_wp_active_steer(ctl_l, img, 6.0, 0.05, 0.0)
    assert st_lat < -0.002, f"Straight EMA wp_lat_assist stayed dead at e=+0.20m: st={st_lat}"

    # 4) Instant downward v_tgt drop for wp_jx_turn (fixes v17_p2 s=269.9..279m throttle-lag into L_s275!)
    ctl_jx = P.Controller(cruise=10.0)
    ctl_jx._vtgt_smooth = 10.0
    ctl_jx._v_pid_ema = 8.9
    ctl_jx._accel_prev = 0.2
    ctl_jx._last_thr_t = 0.0
    ctl_jx.t_run = 0.1
    a_jx, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl_jx, v=8.9, dt=0.05, cand={"cruise": 10.0, "wp_jx_turn": 4.65}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert ctl_jx._vtgt_smooth == pytest.approx(4.65)
    assert a_jx < 0.1, f"wp_jx_turn lagged downward drop and kept pressing throttle: a={a_jx}"

    # 5) Post-S1 ped-release wp_curve micro-brake snap fix (clear_rs t=96.90 v=0.29 brk=0.008 -> accel==0.0!)
    ctl_rel = P.Controller(cruise=8.33)
    ctl_rel._accel_prev = -1.25
    ctl_rel._v_pid_ema = 0.29
    a_rel, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl_rel, v=0.29, dt=0.05, cand={"cruise": 8.33, "wp_curve": 4.65}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert a_rel >= 0.0, f"Stale post-ped micro-brake leaked on wp_curve at v=0.29: a={a_rel}"

    # 6) Progressive straight-only post-turn centering (s=227..238 stop3 / s=1564..1574 tl19):
    #    Active when wp_cmd=='S', not wp_in_turn, d10<6.5m even if nh_on==1; firmer at |e|=0.65m than |e|=0.18m!
    ctl_pt = P.Controller(cruise=8.33)
    ctl_pt.dbg_r25 = dict(wp_cmd="S", nh_on=1)
    ctl_pt.steer_prev = 0.0
    ctl_pt._wp_last = dict(
        steer=0.0, lat=dict(e=0.65, psi=0.02, sd_e=0.06, W=3.5),
        d8_aux=4.8, d10_aux=5.2, driv_mask=None, aux_seg=None,
    )
    st_pt, _, _ = lateral_guard.compute_wp_active_steer(ctl_pt, img, 4.4, 0.05, 0.0)
    assert st_pt < -0.025, f"Post-turn straight recovery too weak at e=+0.65m: st={st_pt}"
    # Must NOT fire on wide multi-lane L approach (s=709 d10=7.95m, wp_cmd='L')!
    ctl_w = P.Controller(cruise=8.33)
    ctl_w.dbg_r25 = dict(wp_cmd="L", nh_on=1)
    ctl_w.steer_prev = 0.0
    ctl_w._wp_last = dict(
        steer=0.0, lat=dict(e=-1.05, psi=0.0, sd_e=0.08, W=3.5),
        d8_aux=7.5, d10_aux=7.95, driv_mask=None, aux_seg=None,
    )
    st_w, _, _ = lateral_guard.compute_wp_active_steer(ctl_w, img, 4.0, 0.05, 0.0)
    assert st_w == pytest.approx(0.0)


def test_v17_p5_tl_chatter_10hz_fir_post_s3_ped_and_rturn_exit_taper(fsd_opts, monkeypatch):
    """CARLA v17_p4 -> v17_p5 forensic replay tests:
    1. Standstill red-TL anti-flicker (HRN s=1394.1 / s=1719.2): brief 20-frame (1.0s) rain dropout at v=0
       keeps red locked (tl_lost=40), weak rain-night green requires 3 ticks, and standstill green release
       applies cooldown even when held < 0.4s.
    2. 3-tap binomial FIR [0.25, 0.50, 0.25] completely cancels 10Hz alternating velocity ripple (6.91 <-> 6.82)
       into PID (HRN 48.2% high-speed jerk^2 limit-cycle fix) + post-limiter micro-brake zeroing (-0.55..0 -> 0).
    3. Post-S3 already-crossed left-sidewalk pedestrian (HRN t=525.35 Y=+1.90 dY=+0.20 & t=525.50 Y=+2.33 dY=-1.26
       after outward chord +1.79->+2.33) does NOT false-brake (unb=0!), while genuine inward crosser still stops!
    4. Low-speed non-emergency ped (Z=8.5m, v=0.60) coasts cleanly (accel==0.0) while close ped (Z=6.0m) brakes!
    5. Wide-open right-turn exit alignment taper (-84 < td <= -64 deg, d10 >= 3.8m) and severe early R->L exit
       (td=-62 deg, R_s680 -> tl705) pull bus cleanly into lane center."""
    img = np.zeros((360, 640, 3), dtype=np.uint8)

    # 1) Standstill red-TL anti-flicker
    C.OPTS["det_backend"] = "yolo11n"
    C.OPTS["tlight"] = True
    ctl = P.Controller(cruise=8.33)
    ctl.tl = tl_fsm.init_tl_state()
    ctl.dbg_r25 = dict(wp_cmd="S")
    live = {"det": dict(color="red", box=(310, 130, 10, 26), Z=30.0, score=0.80, p_cls=0.95)}
    monkeypatch.setattr(tl_fsm.dl_detector, "detect_tl_yolo", lambda im, yh, already_active=False: live["det"])
    monkeypatch.setattr(tl_fsm.dl_detector, "detect_ped_tl_yolo", lambda im, yh: None)
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (295, 2.0))
    for _ in range(5):
        ctl._tl_logic(img, v=0.0, dt=0.05, center=None, y_h=C.CY)
    assert ctl.tl["col"] == "red"
    # 20 frames (1.0s) of heavy-rain dropout at v=0 -> MUST remain locked red!
    live["det"] = None
    for _ in range(20):
        v_tl, _ = ctl._tl_logic(img, v=0.0, dt=0.05, center=None, y_h=C.CY)
        assert ctl.tl["col"] == "red" and v_tl is not None
    # Weak rain-night green (score=0.45, p_cls=0.75) at standstill -> 2 ticks NOT enough, 3rd tick releases with cooldown!
    ctl.tl["held"] = 0.15  # >= 0.10s, < 0.4s
    live["det"] = dict(color="green", box=(310, 130, 10, 26), Z=30.0, score=0.45, p_cls=0.75)
    for _ in range(2):
        ctl._tl_logic(img, v=0.0, dt=0.05, center=None, y_h=C.CY)
    assert ctl.tl["col"] == "red"
    ctl._tl_logic(img, v=0.0, dt=0.05, center=None, y_h=C.CY)
    assert ctl.tl["col"] == "green" and ctl.tl.get("cool_t", 0.0) >= 2.0

    # 2) 3-tap binomial FIR exact 10Hz null on alternating 6.91 <-> 6.82 m/s
    ctl_fir = P.Controller(cruise=8.33)
    ctl_fir._accel_prev = 0.78
    outs = []
    for k in range(10):
        vk = 6.91 if (k % 2 == 0) else 6.82
        a_out, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
            ctl_fir, v=vk, dt=0.05, cand={"cruise": 8.33, "adaptive_wx": 7.60}, a_ff=None, a_tl=None,
            a_ped=None, ped_info=[], lead=None, adapt_risk=0.80, v_cw_eff=6.5,
        )
        outs.append((ctl_fir._v_pid_ema, a_out))
    # After 2-sample warmup, v_pid_ema is strictly constant 6.865 -> zero 10Hz PID ripple!
    for vp, _ in outs[2:]:
        assert vp == pytest.approx(6.865, abs=1e-6)

    # 3) Post-S3 left-sidewalk pedestrian (HRN t=525.35 & t=525.50) rejected; real inward crosser stops!
    ctl_p = P.Controller(cruise=8.33)
    ctl_p._adapt_risk = 0.90  # pad=0.53 -> CORRIDOR_HALF+pad=2.03
    tr_away = types.SimpleNamespace(Y=1.90, dY=0.20, Z=7.7, hits=2, misses=0, appr_n=0, box=(200, 180, 30, 80))
    hit_away, _, _ = longitudinal_acc.ped_conflict(ctl_p, tr_away, v=0.80)
    assert hit_away is False, "Leaving pedestrian at Y=+1.90, dY=+0.20 triggered false outer-pad stop"

    yh_out = deque([(524.50, 1.79), (524.55, 1.92), (524.60, 2.09), (525.35, 2.15), (525.50, 2.33)], maxlen=16)
    tr_spike = types.SimpleNamespace(
        Y=2.33, dY=-1.26, Z=7.7, hits=30, misses=0, appr_n=3, box=(200, 180, 30, 80), _y_disp_hist=yh_out,
    )
    hit_spike, _, _ = longitudinal_acc.ped_conflict(ctl_p, tr_spike, v=0.95)
    assert hit_spike is False, "Post-S3 sidewalk ped with outward history + 1-tick dY=-1.26 glitch caused false unb"

    yh_in = deque([(10.00, 2.95), (10.10, 2.75), (10.20, 2.55), (10.30, 2.35), (10.40, 2.15)], maxlen=16)
    tr_real = types.SimpleNamespace(
        Y=2.15, dY=-2.00, Z=9.0, hits=10, misses=0, appr_n=3, box=(200, 180, 30, 80), _y_disp_hist=yh_in,
    )
    hit_real, _, _ = longitudinal_acc.ped_conflict(ctl_p, tr_real, v=4.5)
    assert hit_real is True, "Genuine inward S3 crosser must still trigger full stop!"

    # 4) Low-speed non-emergency ped coast (Z=8.5m, v=0.60) vs close emergency ped brake (Z=6.0m, v=0.60)
    ctl_pc = P.Controller(cruise=8.33)
    ctl_pc._accel_prev = -0.20
    p_far = types.SimpleNamespace(Z=8.5, Y=0.2, dY=0.0)
    a_pc, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl_pc, v=0.60, dt=0.05, cand={"cruise": 8.33, "ped": 0.4}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[(p_far, True, 0.0, 14.0)], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert a_pc == pytest.approx(0.0), f"Non-emergency low-speed ped Z=8.5m should coast smoothly: a={a_pc}"
    p_close = types.SimpleNamespace(Z=6.0, Y=0.2, dY=0.0)
    a_pe, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl_pc, v=0.60, dt=0.05, cand={"cruise": 8.33, "ped": 0.0}, a_ff=None, a_tl=None,
        a_ped=-1.8, ped_info=[(p_close, True, 0.0, 10.0)], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert a_pe <= -0.30, f"Close ped Z=6.0m must brake immediately (not coast): a={a_pe}"

    # 5) Post-limiter non-hazard micro-brake zeroing (-0.55..0 -> pure coast 0.0) + comfort accel cap
    ctl_mb = P.Controller(cruise=8.33)
    ctl_mb._accel_prev = -0.35
    a_mb, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl_mb, v=5.2, dt=0.05, cand={"cruise": 8.33, "wp_curve": 4.9}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert a_mb == pytest.approx(0.0), f"Non-hazard micro-brake in (-0.55, 0) leaked: a={a_mb}"
    ctl_cap = P.Controller(cruise=10.0)
    ctl_cap._accel_prev = 2.25
    a_cap, _, _, _, _, _ = longitudinal_acc.evaluate_acc_and_longitudinal(
        ctl_cap, v=4.0, dt=0.05, cand={"cruise": 10.0}, a_ff=None, a_tl=None,
        a_ped=None, ped_info=[], lead=None, adapt_risk=0.0, v_cw_eff=6.5,
    )
    assert a_cap <= 2.301, f"Comfort positive accel cap exceeded: a={a_cap}"

