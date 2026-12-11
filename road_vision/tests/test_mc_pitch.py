"""R7-5: the mc ground residual must cancel flat ground texture (shadow bands) when the camera pitch changed by 0.8 deg
across the odometry baseline (noise ON: +-0.5 deg at 0.7 Hz). The old +-0.3 deg search saturates and leaves residual on
horizontal ground edges; mc_pitch_wide finds the pitch and the flat road stays residual-free."""
import os, sys, math
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from road_vision import config as C
from road_vision.perception import upright as U

GX0, GX1, GY = 2.5, 80.0, 30.0                         # rendered ground patch (m), wider than the IPM and the image

def _ground():
    rng = np.random.default_rng(0)
    n = int((GX1 - GX0 + 10) / U.RES)
    T = cv2.GaussianBlur(rng.uniform(90, 130, (n, int(2 * GY / U.RES))).astype(np.float32), (0, 0), 3)
    for r in range(40, n, 70):                           # dark shadow bands across the road, 1.5-3 m deep
        T[r: r + rng.integers(15, 30)] *= 0.55
    return T                                             # row 0 = farthest, 0.1 m/row like the IPM

def _frame(T, s, th):
    """Camera image of the flat textured ground with the bus at odometry s (m) and camera pitch th (rad)."""
    rows = int((GX1 - GX0) / U.RES)
    r0 = len(T) - rows - int(round(s / U.RES))
    patch = T[r0: r0 + rows]
    src = np.float32([[0, 0], [patch.shape[1], 0], [patch.shape[1], rows], [0, rows]])
    dst = np.float32([U.ground_to_pixel_pitched(X, Y, th) for X, Y in [(GX1, GY), (GX1, -GY), (GX0, -GY), (GX0, GY)]])
    img = cv2.warpPerspective(patch, cv2.getPerspectiveTransform(src, dst), (C.IMG_W, C.IMG_H), borderValue=200)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

def _run(wide):
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, mc_pitch_wide=wide)
    gm, T, v, dt = U.GroundMotion(), _ground(), 10.0, C.DT
    for k in range(11):                                   # pitch flips by 0.8 deg between frame k and k-5 (the ~2.5 m ref)
        res, p = gm.update(_frame(T, v * dt * (k + 1), math.radians(0.8) * (k % 2)), v, 0.0, dt)
    near = res[int(C.IMG_H * 0.75):]
    return abs(math.degrees(p)), float(near.mean())

def test_wide_pitch_search_cancels_flat_ground():
    p_wide, r_wide = _run(True)
    p_old, r_old = _run(False)
    assert abs(p_old - 0.3) < 1e-6                         # old search pinned at its bound
    assert 0.5 < p_wide < 1.2 - 1e-6                      # found inside the wide range (ref pitch is taken as 0: ~1.0)
    assert r_wide < 0.005 and r_old > 0.05, (r_wide, r_old)
