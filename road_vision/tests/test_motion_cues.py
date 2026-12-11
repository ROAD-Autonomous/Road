"""R8-30 motion_cues: band edge and shift helpers on synthetic patches (behaviour, not tuning)."""
import numpy as np
from road_vision import config as C
from road_vision.perception import motion_cues as M

def frame(band_row, ref_rows=(), w=C.IMG_W, h=C.IMG_H):
    g = np.full((h, w, 3), 95, np.uint8)
    g[band_row - 20:band_row, 100:200] = 25                       # dark under-car band ending at band_row
    for r in ref_rows:
        g[int(r):int(r) + 2, 210:250] = 230                        # road marks beside the car
    return g

def test_band_edge_and_static_shift():
    g = M._gray(frame(260))
    y = M.band_edge_row(g, (100, 230, 200, 260))
    assert abs(y - 260) < 1.0
    assert M.static_shift(C.CY, 10.0) == 0.0 and M.static_shift(C.CY + 60, 10.0) > M.static_shift(C.CY + 30, 10.0)

def test_shift_1d_recovers_translation():
    a = np.zeros(40); a[15:18] = 100
    b = np.roll(a, 3)
    assert abs(M._shift_1d(a, b) - 3) < 0.3
    assert M._shift_1d(np.zeros(40), b) is None                   # no texture -> no estimate

def test_parked_vs_moving_sign():
    v = 10.0; y0 = 260
    ds = M.static_shift(y0, v)
    ref0 = (y0 - 5, y0 + 8)
    prev = frame(y0, ref0)
    # parked: band and road marks both move with the static-ground shift -> ~0 own speed
    cur_p = frame(int(round(y0 + ds)), [r + M.static_shift(r, v) for r in ref0])
    vp, dp = M.contact_band_motion(prev, cur_p, (100, 240, 200, y0), (100, 240, 200, y0 + ds), v)
    # moving away: band does not move down at all
    cur_m = frame(y0, [r + M.static_shift(r, v) for r in ref0])
    vm, dm = M.contact_band_motion(prev, cur_m, (100, 240, 200, y0), (100, 240, 200, y0), v)
    assert abs(dp["v_noref"]) < abs(dm["v_noref"]) and dm["v_noref"] > 0

def test_wheel_cue_uniform_wheel_is_zero():
    f = frame(260)
    assert M.wheel_texture_change(f, f, (100, 230, 200, 260), (100, 230, 200, 260)) == 0.0
