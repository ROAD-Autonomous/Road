"""R7-5b: a right 'line' locked onto an adjacent-lane car edge (steep parabola Y = -0.058 X^2 + 1.70 X - 13.9, seen in
s9n s503 ON) has the right lane width at X = 10 m only. With lane_pair_chk the centre must stay on the true lane
(left line Y = +1.75) instead of the average that sat ~5 m sideways at 6 m (synthetic image)."""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from road_vision import config as C
from road_vision.perception.lane import LaneDetector
from road_vision.perception.distance import ground_to_pixel

BAD = np.array([-0.058, 1.70, -13.9])

def _img():
    img = np.full((C.IMG_H, C.IMG_W, 3), 80, np.uint8)
    for f in (lambda X: 1.75, lambda X: float(np.polyval(BAD, X))):
        pts = [ground_to_pixel(X, f(X)) for X in np.arange(6.0, 30.0, 0.2)]
        pts = np.int32([p for p in pts if 0 <= p[0] < C.IMG_W and 0 <= p[1] < C.IMG_H])
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (255, 255, 255), 3)
    return img

def _center(chk):
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, lane_pair_chk=chk)
    L = LaneDetector()
    L.fits = [np.array([0.0, 0.0, 1.75]), BAD.copy()]; L.hold_conf = [1.0, 1.0]
    L.center = np.array([0.0, 0.0, 0.0])
    c, conf, _ = L.detect(_img())
    return max(abs(np.polyval(c, X)) for X in (6.0, 10.0, 16.0))

def test_pair_check_rejects_car_edge_line():
    assert _center(False) > 2.0        # old 10 m-only check: averaged with the car edge
    assert _center(True) < 0.3
