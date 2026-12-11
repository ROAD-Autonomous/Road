"""R20: route_ppt right curve after stop2 — asphalt-region lane-line gate and kinematic est_lat hold.
Tested offline on r20 raw frames (CARLA 미검증)."""
import csv
import os
import cv2
import numpy as np
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception import lane as LN, lane_viz as V

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "r20")


def test_opts_carla_only():
    for k in ("lane_asphalt", "lat_odo_gate"):
        assert not C.OPTS_DEFAULT[k]
    assert not K.CARLA_OPTS["lane_asphalt"]                     # R22: asphalt off in CARLA (R24: gate off too)


def test_lat_odo_gate_rejects_three_metre_jump():
    g = LN.LatOdoGate()
    g.center = np.array([0.0, 0.0, 0.35])                    # est_lat = -0.35
    jumped = np.array([0.0, 0.0, -3.41])                      # est_lat = +3.41 (CARLA R20 t 73.60-73.75 s)
    c, conf = g.step(jumped, 1.0, 7.0, 0.06, 0.05)
    assert c is None and conf == 0 and g.held > 0             # R21: reject the jump, do not emit a predicted centre
    # a small consistent update is accepted
    g2 = LN.LatOdoGate()
    g2.center = np.array([0.0, 0.0, 0.35])
    c2, _ = g2.step(np.array([0.0, 0.0, 0.40]), 1.0, 7.0, 0.06, 0.05)
    assert abs(V.est_lat(c2) - (-0.40)) < 0.05 and g2.held == 0


def test_asphalt_curb_is_not_a_lane_line():
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, lane_asphalt=True, lane_band=True, lane_ridge=True)
    try:
        im = cv2.imread(os.path.join(DATA, "raw_073.75.jpg"))
        assert im is not None
        bev = LN.asphalt_bev(im)
        yL, yR = LN.road_edges(bev, 8.0)
        assert -4.0 <= yR <= -2.0                                 # curb, not the BEV edge (-6) or the lane solid (~-1.5)
        L = LN.LaneDetector()
        L.detect(im)
        if L.fits[1] is not None:
            assert float(np.polyval(L.fits[1], 8.0)) > yR + LN.CURB_M   # a kept right line is not the curb
        # a synthetic line on the sidewalk is rejected
        sidewalk = np.array([0.0, 0.0, yR - 1.0])
        fits, confs = [None, sidewalk], [0.0, 1.0]
        L.fits = [None, sidewalk]; L.hold_conf = [0.0, 1.0]
        L._apply_asphalt(im, fits, confs)
        assert fits[1] is None
    finally:
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)


def test_w72_77_jump_held_on_raw_frames():
    """Warm-start at t 73.25 (csv est, last good frame before the jump) then vision-only on t 73.50-74.00."""
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, lane_asphalt=True, lat_odo_gate=True, lane_band=True, lane_ridge=True)
    try:
        meta = {f"{float(r['t']):.2f}": r for r in csv.DictReader(open(os.path.join(DATA, "frames.csv")))}
        L, g, prev = LN.LaneDetector(), LN.LatOdoGate(), None
        out = {}
        for name in ("073.25", "073.50", "073.75", "074.00"):
            t = float(name); r = meta[f"{t:.2f}"]
            im = cv2.imread(os.path.join(DATA, f"raw_{name}.jpg"))
            c, conf, _ = L.detect(im)
            v, st = float(r["v"]), float(r["steer_rad"])
            dt = 0.25 if prev is None else t - prev
            if prev is None:
                g.center = np.array([0.0, 0.0, -float(r["est_lat_m"])]); c, conf = g.center, 1.0
            else:
                c, conf = g.step(c, conf, v, st, dt)
            if c is not None:
                L.center, L.conf = c, conf
            out[t] = (None if c is None else V.est_lat(c), float(r["gt_lat_cam_m"]), float(r["est_lat_m"]))
            prev = t
        # t 73.50-73.75 is the documented 3.76 m jump (csv est +3.41 at t 73.75), inside the 0.5 s hold window.
        for t in (73.50, 73.75):
            est, gt, csv_est = out[t]
            if t == 73.75:
                assert csv_est > 3.0
            if est is not None:
                assert abs(est - gt) < 0.5, (t, est, gt)
            assert est is None or est < 1.0, (t, est)         # the jumped +3.4 m fit is not used
    finally:
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
