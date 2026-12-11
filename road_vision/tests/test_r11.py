"""R11: tests from the real CARLA R10 lane_only run (reports/carla_laptop/r10_lane_only/frames.csv) and the R9a calib,
plus the kinematic replay of the curve exit. CARLA itself is not run here."""
import csv, json, math, os
import numpy as np
import pytest
from carla_bridge import config as K
from carla_bridge import adapter as A
from road_vision import config as C
from road_vision.control import planner as P
from eval import kin_replay as KR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "reports", "carla_laptop", "r10_lane_only")
CAL = os.path.join(ROOT, "reports", "carla_laptop", "r9a", "calib.json")

def frames():
    rows = list(csv.DictReader(open(os.path.join(RUN, "frames.csv"), encoding="utf-8-sig")))
    return {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in
            ("t", "gt_lat_m", "gt_lat_cam_m", "est_lat_m", "v", "accel", "brake")}, rows

def test_camera_geometry_from_run():
    j = json.load(open(next(os.path.join(RUN, f) for f in os.listdir(RUN) if f.startswith("carla_") and f.endswith(".json")), encoding="utf-8"))
    rows = j["rows"] if "rows" in j else j.get("results", j)
    r = rows[0] if isinstance(rows, list) else rows
    cam_fwd = 5.14 - r["rear_axle_dx_m"]                    # camera at the front bumper (bbox extent x 5.14 m)
    assert cam_fwd == pytest.approx(7.755, abs=1e-3)
    f, _ = frames()
    i = int(np.argmin(np.abs(f["t"] - 30.0)))
    head = math.degrees(math.atan2(f["gt_lat_cam_m"][i] - f["gt_lat_m"][i], cam_fwd))
    assert 6.5 < head < 7.5                                  # Elon: 1 m camera-vs-axle gap ~ 7 deg heading

def test_perception_matches_gt_at_camera_and_lane_width():
    """est_lat is the camera-point offset; it matches GT at the camera, not at the rear axle. On t 30-40 s only the
    yellow centre line is fitted (overlay 30.0, 35.0), centre = line - LANE_W/2: median bias -> Town10 width ~3.5 m."""
    f, _ = frames()
    m = (f["t"] >= 30) & (f["t"] < 40)
    d_cam = f["est_lat_m"][m] - f["gt_lat_cam_m"][m]
    d_rear = f["est_lat_m"][m] - f["gt_lat_m"][m]
    assert np.abs(np.median(d_cam)) < 0.05 and np.abs(d_cam).mean() < 0.05
    assert np.abs(d_rear).mean() > 0.3
    w = C.LANE_W + 2 * np.median(d_cam)
    assert 3.4 < w < 3.6

def test_kinematic_replay_curve_exit():
    """Ideal perception + the planner steering law: rear axle swings wide on a R40 curve exit even with no perception
    error (geometry of a >= 13 m lookahead from the rear axle). Using the CARLA camera->axle 7.755 m instead of the sim
    8.6 m reduces the swing."""
    a = KR.simulate(R=40.0, v=3.0, cam_fwd=7.755, cam_fwd_ctl=8.6, tau=0.5)
    b = KR.simulate(R=40.0, v=3.0, cam_fwd=7.755, cam_fwd_ctl=7.755, tau=0.5)
    assert a[:, 1].max() > 0.7                               # R10 CARLA: rear max +0.877 m on exit
    assert np.abs(b[:, 1]).max() < np.abs(a[:, 1]).max() - 0.1
    assert C.CAM_FWD == 8.6                                  # replay restores the sim geometry

def test_crosswalk_ff_cap_matches_t0_case():
    """t=0 CARLA: zebra 6-8 m ahead at 7.415 m/s -> feed-forward (V_CW^2 - v^2) / 2(cw_d - 2) <= -5 -> brake 1.0."""
    f, rows = frames()
    assert rows[0]["brake_reason"] == "crosswalk" and f["brake"][0] == 1.0 and f["accel"][0] == -5.0
    v = f["v"][0]
    # accel -5.0 (clipped) needs cw_d - 2 <= (v^2 - V_CW^2) / 10 -> the zebra was <= 6.6 m ahead (IPM starts at 6 m)
    assert 2.0 + (v * v - P.V_CW ** 2) / 10.0 == pytest.approx(6.6, abs=0.05)
    for cw_d in (6.0, 6.5):
        raw = (P.V_CW ** 2 - v * v) / (2 * max(cw_d - 2.0, 0.5))
        assert raw < -4.9
        assert max(raw, -P.A_CW_FF_MAX) == -P.A_CW_FF_MAX
    assert C.OPTS_DEFAULT["cw_ff_cap"] and C.OPTS_DEFAULT["cw_unseen_release"] and not C.OPTS_DEFAULT["lane_mem"]

def test_r9a_brake_table_now_applied_and_pedal():
    try:
        ap = K.apply_calib(CAL)
        assert "BRK_MAP" in ap and K.BRK_MAP[-1] == [1.0, 16.336]
        _, br, _ = A.control_from_cmd(0.0, -5.0, 70.0, 7.4)
        assert br == pytest.approx(5.0 / 5.41 * 0.2, abs=1e-3)          # was 1.0 with the linear 5 m/s^2 default
        _, br, _ = A.control_from_cmd(0.0, -P.A_CW_FF_MAX, 70.0, 7.4)
        assert br == pytest.approx(2.5 / 5.41 * 0.2, abs=1e-3)
        assert not K.brk_revalidate("brk_map", [[0, 0], [0.5, 10.0], [1.0, 25.0]])   # beyond the CARLA-based bound
        assert not K.brk_revalidate("thr_map", [[0, 0], [0.5, 1.0], [1.0, 2.0]])
    finally:
        K.apply_calib(os.path.join(ROOT, "nonexistent_calib.json"))

def test_lane_memory_follows_straight_and_falls_back():
    from road_vision.control.pure_pursuit import LaneMemory, steer
    m = LaneMemory(ld_min=11.0)
    fit = np.array([0.0, 0.0, 0.5])                          # lane centre 0.5 m left, straight
    assert m.steer(fit, 3.0) == pytest.approx(steer(fit, 3.0))   # empty memory -> plain pure pursuit
    for _ in range(80):
        m.update(fit, 3.0, 0.0, 0.05)
    assert m.steer(fit, 3.0) > 0
