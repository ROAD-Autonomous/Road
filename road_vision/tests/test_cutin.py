"""R7-3 S9: side-vehicle tracking on occluder blobs. Fake occluder detections (camera frame, straight lane, centre = 0):
a parked car stays an occluder; a car driving in the adjacent lane is dropped from the occluders and is not a cut-in;
a car moving laterally into the ego lane becomes the ACC pre-swap target before its centre is in the lane.
R7-3c: moving/parked comes from the ground-contact edge residual (upright.contact_motion), not from ego speed + dZ."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from road_vision import config as C
from road_vision.control.planner import Controller

CENTER = np.array([0.0, 0.0, 0.0])

def _occ(Z, Y_out):
    """Occluder dict as objects.detect_peds_occluders returns it: box from a 1.8 m wide, 1.5 m tall rear face, right side."""
    yb = C.CY + C.F * C.CAM_H / Z
    w, h = C.F * 1.8 / Z, C.F * 1.5 / Z
    x_out = C.CX - Y_out * C.F / Z                      # outer (right) edge column
    return dict(box=(int(x_out - w), int(yb - h), int(w), int(h)), Z=Z, Y_in=Y_out + 1.8, Y_out=Y_out, inlane=False, W_b=1.8)

def _run(z0, v_obj, y0, vy, v_ego=10.0, n=60):
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, cutin=True)
    ctl, dt, out, first_cut = Controller(), C.DT, None, None
    for k in range(n):
        ctl.n_frame += 1
        Z = z0 + (v_obj - v_ego) * k * dt
        Y = y0 + vy * k * dt
        oc = _occ(Z, Y)
        res = np.zeros((C.IMG_H, C.IMG_W), bool)      # mc residual: a moving car's contact edge leaves a band, a parked one none
        if v_obj > 0:
            x, y, w, h = oc["box"]
            res[y + h - 2: y + h + 1, x: x + w] = True
        out = ctl._side_vehicles([oc], CENTER, v_ego, dt, res)
        if ctl.cutin is not None and first_cut is None:
            first_cut = (k, Y + 1.8)                       # frame, inner edge (lane frame) at the first pre-swap
    return ctl, out, first_cut

def test_parked_car_stays_occluder():
    ctl, out, cut = _run(40.0, 0.0, -4.4, 0.0)
    assert len(out) == 1 and cut is None

def test_adjacent_lane_traffic_is_not_occluder_nor_cutin():
    ctl, out, cut = _run(30.0, 6.0, -4.4, 0.0)
    assert out == [] and cut is None

def test_cutin_preswap_before_entering_lane():
    ctl, out, cut = _run(25.0, 6.0, -4.4, 1.0)
    assert cut is not None
    k, inner = cut
    assert inner < -1.0            # inner edge still outside the ego-lane detector's 1.0 m centre window
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)

def teardown_module(_):
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)

def test_contact_motion_band():
    from road_vision.perception.upright import contact_motion
    res = np.zeros((C.IMG_H, C.IMG_W), bool)
    assert contact_motion(res, (100, 200, 40, 30)) == 0.0
    res[228:231, 100:140] = True
    assert contact_motion(res, (100, 200, 40, 30)) == 1.0
    assert contact_motion(None, (100, 200, 40, 30)) is None
