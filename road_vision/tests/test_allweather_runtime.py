"""Comprehensive unit tests for Pure-Vision All-Weather & Night Perception, Decision, and Tesla FSD V15 Control.
Covers (no CARLA needed):
  1. wp_head aux_seg (3-ch & 2-ch) replacement of brittle HSV freespace.road_mask and HLS centerline.yellow_line
  2. Strict vehicle-only traffic light filtering (solid-red sign/billboard/brake-light rejection + dark night & wet-halo invariance)
  3. tl_id=22 active-track right-margin corridor extension ([0.22W, 0.80W] initial -> [0.16W, 0.90W] active)
  4. Wet-road puddle reflection suppression & night-safe pedestrian filtering
  5. Uncertainty-aware (wp_head b_eff) & visibility-aware adaptive cruise/ACC/ped/jerk safety scaling
  6. Tesla FSD comfort: sync_external_accel anti-spike, dead-straight micro-wobble smoothing, corner-entry prep,
     side_vision DwellSideMonitor, and multi-lap WPCommandQueue wrap.
"""
from collections import deque
import math
import os
import sys
import pathlib
import numpy as np
import cv2
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from road_vision import config as C
from road_vision.control import planner as P
from road_vision.control.planner import Controller
from road_vision.nav.commands import WPCommandQueue
from road_vision.perception import centerline as CL
from road_vision.perception import distance as D
from road_vision.perception import dl_detector
from road_vision.perception import freespace as FS
from road_vision.perception import lathead
from road_vision.perception import side_vision
from road_vision.perception import wphead


@pytest.fixture(autouse=True)
def _restore_opts():
    saved = dict(C.OPTS)
    yield
    C.OPTS.clear()
    C.OPTS.update(saved)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_day_road_img():
    """ClearNoon-like synthetic 640x360 image with realistic luma (~130) & contrast (std ~48)."""
    img = np.full((C.IMG_H, C.IMG_W, 3), 130, dtype=np.uint8)
    img[:170, :] = (210, 185, 160)        # bright sky/buildings
    img[170:360, :120] = (175, 175, 175)  # left sidewalk
    img[170:360, 520:] = (175, 175, 175)  # right sidewalk
    img[170:360, 120:520] = (92, 92, 92)  # asphalt road
    return img


def _make_night_road_img():
    """Dark night 640x360 image (luma ~20) where daytime HSV freespace/HLS yellow fail."""
    img = np.full((C.IMG_H, C.IMG_W, 3), 20, dtype=np.uint8)
    img[200:360, 140:500] = (18, 22, 26)
    return img


def _make_aux_seg_from_full(driv_full=None, lane_full=None, yel_full=None, crop_top=0.45):
    """Build a (3, 36, 112) sigmoid-probability aux_seg tensor from full-frame (360, 640) masks."""
    H, W = C.IMG_H, C.IMG_W
    y0 = int(round(H * crop_top))
    out = np.zeros((3, 36, 112), dtype=np.float32)
    for ch, m in enumerate((driv_full, lane_full, yel_full)):
        if m is not None:
            crop = m[y0:, :].astype(np.float32)
            out[ch] = cv2.resize(crop, (112, 36), interpolation=cv2.INTER_AREA)
    return out


def _draw_ground_band(mask, y_left, y_right, x_near=6.0, x_far=30.0):
    pts = [D.ground_to_pixel(X, Y) for X, Y in (
        (x_near, y_left), (x_far, y_left), (x_far, y_right), (x_near, y_right),
    )]
    cv2.fillPoly(mask, [np.int32(np.round(pts))], 1)
    return mask


def _make_tl_patch(kind="day_red", w=16, h=42):
    """Create a synthetic BGR image containing a traffic light or distractor at box (x, y, w, h)."""
    img = np.full((360, 640, 3), 22 if "night" in kind else 160, dtype=np.uint8)
    x, y = 300, 90
    if kind == "day_red":
        img[y:y + h, x:x + w] = (35, 35, 35)  # dark housing
        cv2.circle(img, (x + w // 2, y + h // 5), max(2, w // 3), (20, 20, 245), -1)  # top red lamp
    elif kind == "night_red_halo":
        img[y:y + h, x:x + w] = (12, 12, 12)  # pitch-dark night housing
        # Bright red lamp + wider wet-lens halo in upper half, lower third remains dark unlit housing
        cv2.circle(img, (x + w // 2, y + h // 5), max(3, w // 2 - 1), (30, 30, 175), -1)
        cv2.circle(img, (x + w // 2, y + h // 5), max(2, w // 3), (40, 40, 255), -1)
    elif kind == "solid_red_sign":
        # Solid-red STOP/YIELD/Getty banner or red brick wall filling >60% of box
        img[y:y + h, x:x + w] = (18, 22, 235)
    elif kind == "bottom_red_banner":
        # Red banner/sign concentrated in lower half (not a vertical top-red 3-lamp vehicle TL)
        img[y:y + h, x:x + w] = (45, 45, 45)
        img[y + h // 2:y + h, x:x + w] = (20, 20, 235)
    elif kind == "bright_billboard_yellow":
        # Bright sunlit billboard / streetlamp glow with no dark housing
        img[y:y + h, x:x + w] = (180, 240, 250)
    elif kind == "night_green":
        img[y:y + h, x:x + w] = (14, 14, 14)
        cv2.circle(img, (x + w // 2, y + int(0.8 * h)), max(2, w // 3), (40, 245, 40), -1)
    return img, (x, y, w, h)


# ---------------------------------------------------------------------------
# 1. Phase B4: aux_seg replacement of HSV freespace & HLS yellow_line
# ---------------------------------------------------------------------------

def test_aux_seg_yellow_line_works_at_night_where_hls_fails():
    night = _make_night_road_img()
    assert CL.yellow_line(night) is None  # HLS sees nothing on dark night road

    yel_full = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(yel_full, y_left=2.15, y_right=1.85)  # yellow line at Y = +2.0 m (left of ego)
    aux3 = _make_aux_seg_from_full(driv_full=np.ones((C.IMG_H, C.IMG_W), np.uint8), yel_full=yel_full)

    yel_mask = wphead.aux_seg_yellow_mask(aux3, img_hw=night.shape[:2], crop_top=0.45, thr=0.45)
    yl = CL.yellow_line_from_mask(yel_mask)
    assert yl is not None
    assert yl["y8"] == pytest.approx(2.0, abs=0.35)
    assert abs(yl["slope"]) < 0.08


def test_aux_seg_2ch_rejects_white_and_keeps_warm_yellow():
    img = np.full((C.IMG_H, C.IMG_W, 3), 50, dtype=np.uint8)
    # Paint white line on right (Y=-1.8) and dim warm yellow line on left (Y=+1.8)
    pts_w = [D.ground_to_pixel(X, Y) for X, Y in ((6.0, -1.65), (28.0, -1.65), (28.0, -1.95), (6.0, -1.95))]
    pts_y = [D.ground_to_pixel(X, Y) for X, Y in ((6.0, 1.95), (28.0, 1.95), (28.0, 1.65), (6.0, 1.65))]
    cv2.fillPoly(img, [np.int32(pts_w)], (220, 220, 220))  # pure white
    cv2.fillPoly(img, [np.int32(pts_y)], (40, 110, 145))   # dim rainy/night warm yellow (fails strict HLS S>100!)

    lane_full = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(lane_full, y_left=-1.65, y_right=-1.95)
    _draw_ground_band(lane_full, y_left=1.95, y_right=1.65)
    aux2 = _make_aux_seg_from_full(driv_full=np.ones((C.IMG_H, C.IMG_W), np.uint8), lane_full=lane_full)[:2]

    ym = wphead.aux_seg_yellow_mask(aux2, img_hw=img.shape[:2], crop_top=0.45, thr=0.45, img_bgr=img)
    yl = CL.yellow_line_from_mask(ym)
    assert yl is not None
    assert yl["y8"] == pytest.approx(1.8, abs=0.35)  # picked the left yellow line, NOT the right white line


def test_controller_uses_aux_seg_instead_of_hsv_and_hls(monkeypatch):
    """When wp_head outputs 3-ch aux_seg, Controller NEVER calls HSV FS.road_mask or HLS CL.yellow_line."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        wp_yellow_guard=True,
        wp_lat_assist=False,
        fsd_smooth=True,
        tlight=False,
        peds=False,
        mc=False,
    )

    # Forbid HSV freespace & HLS yellow_line calls!
    monkeypatch.setattr(FS, "road_mask", lambda img: (_ for _ in ()).throw(AssertionError("HSV road_mask must not be called when aux_seg is present")))
    monkeypatch.setattr(CL, "yellow_line", lambda img, mask=None: (_ for _ in ()).throw(AssertionError("HLS yellow_line must not be called when aux_seg is present")))

    # Straight narrow road (d_right ~ 2.0 m) + lane lines + close yellow center line at Y = +1.45 m
    driv = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv, y_left=2.2, y_right=-2.2)
    lane = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(lane, y_left=1.9, y_right=1.6)
    _draw_ground_band(lane, y_left=-1.6, y_right=-1.9)
    yel = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(yel, y_left=1.60, y_right=1.30)  # Y = +1.45 m -> triggers wp_yellow_guard right bias!
    aux_straight = _make_aux_seg_from_full(driv, lane, yel)

    # Wide junction opening (d_right > 7.0 m, no lane lines)
    driv_jx = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_jx, y_left=5.0, y_right=-7.5)
    aux_jx = _make_aux_seg_from_full(driv_jx, np.zeros_like(lane), np.zeros_like(yel))

    state = {"seg": aux_straight}

    class FakeWP:
        has_aux_seg = True
        has_unified_lat = False
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            t = np.linspace(2.0, 16.0, 8)
            mu = np.stack([t, np.zeros_like(t)], axis=1)
            b = np.full((8, 2), 0.18, dtype=float)
            return dict(mu=mu, b=b, seg=state["seg"], aux_seg=state["seg"], crop_top=0.45, lat=None, ms=4.0, cmd=cmd)

    ctl = Controller(cruise=8.0)
    ctl._wp = FakeWP()
    ctl._wp_k, ctl._wp_last, ctl._wp_tstop = 0, None, 0.0
    ctl.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "L"}]}]})
    night = _make_night_road_img()

    for _ in range(25):
        ctl.step(night, v=5.0, dt=C.DT)
    assert ctl.dbg_r25["aux_seg_on"] == 1
    assert ctl.dbg_r25["wp_yel_src"] == "aux3"
    assert ctl.dbg_r25["nh_on"] == 0                     # straight road stays out of junction even at night!
    assert ctl.dbg_r25["fs_dr10_aux"] == pytest.approx(2.2, abs=0.45)
    assert ctl.dbg_r25["wp_y8"] == pytest.approx(1.45, abs=0.35)
    assert ctl.dbg_r25["wp_yel_bias"] < -0.02            # yellow guard actively biased right!

    # Now switch aux_seg to an open junction -> JunctionDetector must trigger nh_on == 1
    state["seg"] = aux_jx
    for _ in range(25):
        ctl.step(night, v=5.0, dt=C.DT)
    assert ctl.dbg_r25["nh_on"] == 1
    assert ctl.dbg_r25["fs_dr10_aux"] > 6.0


def test_lathead_preprocess_optional_clahe():
    img = _make_night_road_img()
    x_def = lathead.preprocess(img, lathead.SPEC_DEFAULT)
    x_clahe = lathead.preprocess(img, dict(lathead.SPEC_DEFAULT, clahe=True))
    assert x_def.shape == (3, 72, 224) and x_clahe.shape == (3, 72, 224)
    assert np.all(np.isfinite(x_def)) and np.all(np.isfinite(x_clahe))


def test_wphead_resolve_model_path_auto():
    p = wphead.resolve_model_path("auto")
    assert os.path.isabs(p)
    assert p.endswith(".onnx")


# ---------------------------------------------------------------------------
# 2. Strict Vehicle-Only Traffic Light Filtering & tl_id=22 Active Corridor
# ---------------------------------------------------------------------------

def test_no_forbidden_hsv_red_tl_fallback():
    assert not hasattr(dl_detector, "_hsv_red_tl_fallback")


def test_tl_housing_rejects_distractors_and_accepts_day_night_wet():
    img_day, box_day = _make_tl_patch("day_red")
    assert dl_detector._is_valid_tl_housing(img_day, box_day, "red") is True

    img_night, box_night = _make_tl_patch("night_red_halo")
    assert dl_detector._is_valid_tl_housing(img_night, box_night, "red") is True

    img_ng, box_ng = _make_tl_patch("night_green")
    assert dl_detector._is_valid_tl_housing(img_ng, box_ng, "green") is True

    img_sign, box_sign = _make_tl_patch("solid_red_sign")
    assert dl_detector._is_valid_tl_housing(img_sign, box_sign, "red") is False

    img_bot, box_bot = _make_tl_patch("bottom_red_banner")
    assert dl_detector._is_valid_tl_housing(img_bot, box_bot, "red") is False

    img_bb, box_bb = _make_tl_patch("bright_billboard_yellow")
    assert dl_detector._is_valid_tl_housing(img_bb, box_bb, "yellow") is False


def test_tl_brake_light_inside_vehicle_box_rejected(monkeypatch):
    C.OPTS.clear()
    C.OPTS.update(C.OPTS_DEFAULT, det_backend="yolo11n", light_cls=False, fsd_smooth=True, tl_fovea=False)
    img, _ = _make_tl_patch("day_red")
    # Vehicle box encloses a false red TL candidate (rear brake/marker light on a tall truck)
    veh_box = (280, 70, 80, 120)
    tl_box = (300, 90, 14, 34)
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [
        (7, 0.85, veh_box),
        (dl_detector.TRAFFIC_LIGHT, 0.55, tl_box),
    ])
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=tl_box, score=0.55, color="red", Z=18.0, p_cls=0.95)
    ])
    assert dl_detector.detect_tl_yolo(img, C.CY, already_active=False) is None


def test_tl_id22_active_track_right_margin_extension(monkeypatch):
    """Initial lock enforces strict [0.22W, 0.80W] (rejects side-street poles at 0.86W);
    once already_active=True (locked onto red/yellow), widens to [0.16W, 0.90W] to track tl_id=22 to the stop line
    and release cleanly when it turns green."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        tl_noev_s=2.5,
        tl_hold_max_s=40.0,
    )
    img = np.full((360, 640, 3), 24, dtype=np.uint8)
    # Place genuine vertical 3-lamp signal at xc = 0.86 * 640 = 550 px (outside 0.80W=512, inside 0.90W=576)
    x_right, y_right, w_tl, h_tl = 542, 80, 16, 42
    img[y_right:y_right + h_tl, x_right:x_right + w_tl] = (16, 16, 16)
    cv2.circle(img, (x_right + w_tl // 2, y_right + 8), 4, (25, 25, 250), -1)

    cand = dict(box=(x_right, y_right, w_tl, h_tl), score=0.72, color="red", Z=16.0, p_cls=0.96)
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [cand])

    # 1. Strict initial lock rejects xc = 0.86W
    assert dl_detector.detect_tl_yolo(img, C.CY, already_active=False) is None
    # 2. Active track accepts xc = 0.86W
    hit = dl_detector.detect_tl_yolo(img, C.CY, already_active=True)
    assert hit is not None and hit["color"] == "red"
    # 3. Way outside even active margin (0.94W) is still rejected
    far_box = (594, 80, 16, 42)
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [dict(cand, box=far_box)])
    assert dl_detector.detect_tl_yolo(img, C.CY, already_active=True) is None

    # 4. End-to-end Controller._tl_logic: locks at 0.72W, stays locked as pole drifts to 0.86W, releases on green!
    ctl = Controller(cruise=8.0)
    ctl.tl = dict(hist=deque(maxlen=10), lost=0, col=None, d=None, meas=False, go=False, box=None)
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: None)

    x_init = 452  # xc = 460 = 0.72W
    img[y_right:y_right + h_tl, x_init:x_init + w_tl] = (16, 16, 16)
    cv2.circle(img, (x_init + w_tl // 2, y_right + 8), 4, (25, 25, 250), -1)
    live = {"box": (x_init, y_right, w_tl, h_tl), "color": "red", "Z": 36.0}
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=live["box"], score=0.75, color=live["color"], Z=live["Z"], p_cls=0.96)
    ])

    for _ in range(5):
        v_tl, _ = ctl._tl_logic(img, 5.0, C.DT, None, C.CY)
    assert ctl.tl["col"] == "red" and v_tl is not None

    # Signal now drifts to 0.86W (3 m before stop line) -> MUST stay locked with noev == 0!
    live.update(box=(x_right, y_right, w_tl, h_tl), Z=29.0)
    for _ in range(8):
        v_tl, _ = ctl._tl_logic(img, 2.0, C.DT, None, C.CY)
    assert ctl.tl["col"] == "red" and ctl.tl["noev"] == 0.0 and v_tl is not None

    # Signal turns GREEN at 0.86W -> green_need=3 releases cleanly!
    img[y_right:y_right + h_tl, x_right:x_right + w_tl] = (16, 16, 16)
    cv2.circle(img, (x_right + w_tl // 2, y_right + 32), 4, (30, 245, 30), -1)
    live["color"] = "green"
    for _ in range(3):
        v_tl, _ = ctl._tl_logic(img, 0.0, C.DT, None, C.CY)
    assert ctl.tl["col"] == "green" and v_tl is None


def test_aux_seg_lane_conf_blanks_crosswalk_and_transverse_bars_at_left_t_junction():
    """Left-only T-junction (s=274.9m) has narrow right curb + crosswalk/stop-bar paint across the floor:
    aux_seg_lane_conf must blank transverse stripes and drop < 0.5 while staying >= 0.7 on straight longitudinal lanes."""
    # 1. Straight road with longitudinal left/right lane lines
    lane_str = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(lane_str, y_left=1.9, y_right=1.6, x_near=6.0, x_far=24.0)
    aux_str = _make_aux_seg_from_full(driv_full=np.ones((C.IMG_H, C.IMG_W), np.uint8), lane_full=lane_str)
    assert wphead.aux_seg_lane_conf(aux_str) >= 0.70

    # 2. Intersection floor with wide transverse stop bar + crosswalk stripes across X=9..13 m (no longitudinal lane lines)
    lane_jx = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(lane_jx, y_left=4.5, y_right=-4.5, x_near=9.0, x_far=12.5)
    aux_jx = _make_aux_seg_from_full(driv_full=np.ones((C.IMG_H, C.IMG_W), np.uint8), lane_full=lane_jx)
    assert wphead.aux_seg_lane_conf(aux_jx) < 0.25


def test_tl_id23_narrow_3px_and_tl_id9_highconf_right_margin(monkeypatch):
    """Verify tl_id=23 (w=3, h=8..9, sc=0.83, p_cls=0.99) and tl_id=9 (xc=0.84W, sc=0.90, p_cls=0.99)
    both lock cleanly while low-conf 3px noise and medium-conf side-street poles remain rejected."""
    C.OPTS.clear()
    C.OPTS.update(C.OPTS_DEFAULT, det_backend="yolo11n", light_cls=True, fsd_smooth=True, tl_fovea=False)
    img = np.full((360, 640, 3), 120, dtype=np.uint8)
    # 1. tl_id=23: narrow 3x9 far red signal in center corridor
    x23, y23, w23, h23 = 316, 162, 3, 9
    img[y23:y23 + h23, x23:x23 + w23] = (25, 25, 25)
    img[y23 + 1:y23 + 3, x23 + 1] = (20, 20, 250)
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(dl_detector, "_fullframe_has_far_tl", lambda: True)
    # High-conf 3px accepted
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=(x23, y23, w23, h23), score=0.83, color="red", Z=42.0, p_cls=0.99)
    ])
    hit23 = dl_detector.detect_tl_yolo(img, C.CY, already_active=False)
    assert hit23 is not None and hit23["color"] == "red"
    # Low-conf 3px rejected
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=(x23, y23, w23, h23), score=0.30, color="red", Z=42.0, p_cls=0.90)
    ])
    assert dl_detector.detect_tl_yolo(img, C.CY, already_active=False) is None

    # 2. tl_id=9: ultra-high-conf CARLA ego-lane signal at xc=0.84W (538 px)
    x9, y9, w9, h9 = 535, 146, 7, 15
    img[y9:y9 + h9, x9:x9 + w9] = (20, 20, 20)
    img[y9 + 2:y9 + 5, x9 + 2:x9 + 5] = (20, 20, 250)
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=(x9, y9, w9, h9), score=0.90, color="red", Z=26.0, p_cls=0.99)
    ])
    hit9 = dl_detector.detect_tl_yolo(img, C.CY, already_active=False)
    assert hit9 is not None and hit9["color"] == "red"
    # Medium-conf side-street signal at xc=0.84W still rejected on initial lock!
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=(x9, y9, w9, h9), score=0.68, color="red", Z=26.0, p_cls=0.96)
    ])
    assert dl_detector.detect_tl_yolo(img, C.CY, already_active=False) is None


def test_tl_id23_stopline_cap_and_top_clipped_gantry_rejected(monkeypatch):
    """Verify (1) spurious far white stripe (>22m / within 12m of far-side gantry) cannot poison st['meas'] and
    block Zs-28.0 or real near-side stop line, and (2) top-edge-clipped under-gantry box (y<=1, h>=48) is rejected."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        tl_noev_s=2.5,
        tl_hold_max_s=55.0,
    )
    img = np.full((360, 640, 3), 120, dtype=np.uint8)
    # 1. Top-clipped under-gantry box (y=0, h=73, Z=5.5m) must be rejected even when already_active=True!
    clip_box = (318, 0, 28, 73)
    img[0:73, 318:346] = (20, 20, 20)
    cv2.circle(img, (332, 12), 5, (20, 20, 250), -1)
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=clip_box, score=0.85, color="red", Z=5.5, p_cls=0.95)
    ])
    assert dl_detector.detect_tl_yolo(img, C.CY, already_active=False) is None
    assert dl_detector.detect_tl_yolo(img, C.CY, already_active=True) is None

    # 2. Far spurious stop line (36m when gantry Z=42m) must NOT poison st['meas']; real 8.4m stop line must lock!
    ctl = Controller(cruise=8.33)
    ctl.tl = dict(hist=deque(["red"] * 4, maxlen=10), lost=0, col="red", d=None, meas=False, go=False, box=None)
    good_box = (316, 140, 6, 16)
    img[140:156, 316:322] = (20, 20, 20)
    img[142:146, 318:320] = (20, 20, 250)
    live = {"Z": 42.0, "line": (210, 36.0)}
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=good_box, score=0.88, color="red", Z=live["Z"], p_cls=0.98)
    ])
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: live["line"])
    ctl._tl_logic(img, v=6.0, dt=C.DT, center=None, y_h=C.CY)
    assert ctl.tl["meas"] is False                        # 36m stripe rejected!
    assert ctl.tl["d"] == pytest.approx(14.0, abs=0.5)    # fell back cleanly to Zs - 28.0 = 14.0 m!

    # Now real near-side stop line enters at 8.4m (gantry Z=36m) -> locks st['meas']=True at 8.4m!
    live.update(Z=36.0, line=(290, 8.4))
    ctl._tl_logic(img, v=5.0, dt=C.DT, center=None, y_h=C.CY)
    assert ctl.tl["meas"] is True
    assert ctl.tl["d"] == pytest.approx(8.4, abs=0.3)


def test_tl_yellow_commit_resets_for_new_red_and_clears_mid_junction(monkeypatch):
    """Bug A (clearnight tl_id=23): stale yellow st['go']=True must immediately reset when a new/far RED enters FOV
    (line_ok >= 6m or Zs >= 38m), while NOT resetting while clearing the committed mid-junction signal (Z=34->20m).
    Bug B (hardrainnight tl_id=22): crossing stop line on GREEN then seeing YELLOW at Z=34m (unmeasured) commits
    cleanly through the junction instead of slamming brakes mid-intersection; a far stoppable yellow still stops."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        tl_noev_s=2.5,
        tl_hold_max_s=55.0,
    )
    img = np.full((360, 640, 3), 24, dtype=np.uint8)
    box = (316, 130, 8, 22)
    img[130:152, 316:324] = (14, 14, 14)
    cv2.circle(img, (320, 134), 3, (20, 20, 250), -1)
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])

    # --- Bug A: stale yellow st['go']=True resets immediately for new RED tl_id=23 ---
    ctl = Controller(cruise=8.33)
    ctl.tl = dict(hist=deque(["red"] * 4, maxlen=10), lost=0, col="red", d=None, meas=False, go=True, go_age=0.5, box=None)
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=box, score=0.88, color="red", Z=44.0, p_cls=0.99)
    ])
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (260, 16.0))
    v_tl, _ = ctl._tl_logic(img, v=6.0, dt=C.DT, center=None, y_h=C.CY)
    assert ctl.tl["go"] is False
    assert ctl.tl["meas"] is True and ctl.tl["d"] == pytest.approx(16.0, abs=0.3)
    assert v_tl is not None

    # --- Bug B: crossed stop line on GREEN (tl_id=22), turns YELLOW at Z=34.5m (unmeasured) -> commits through! ---
    ctl2 = Controller(cruise=8.33)
    ctl2.tl = dict(hist=deque(["green", "green", "yellow", "yellow"], maxlen=10), lost=0, col="green", d=None, meas=False, go=False, box=None)
    img[130:152, 316:324] = (14, 14, 14)
    cv2.circle(img, (320, 141), 3, (20, 230, 250), -1)
    live = {"color": "yellow", "Z": 34.5}
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=box, score=0.88, color=live["color"], Z=live["Z"], p_cls=0.98)
    ])
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: None)
    v_tl2, a_tl2 = ctl2._tl_logic(img, v=5.1, dt=C.DT, center=None, y_h=C.CY)
    assert ctl2.tl["col"] == "yellow" and ctl2.tl["go"] is True
    assert v_tl2 is None and a_tl2 is None

    # Continues clearing even when tl_id=22 turns RED at Z=25m (< 38m, no stop line, go_age < 4s)!
    img[130:152, 316:324] = (14, 14, 14)
    cv2.circle(img, (320, 134), 3, (20, 20, 250), -1)
    live.update(color="red", Z=25.0)
    for _ in range(10):
        v_clr, a_clr = ctl2._tl_logic(img, v=5.5, dt=C.DT, center=None, y_h=C.CY)
        assert v_clr is None and a_clr is None
    assert ctl2.tl["go"] is True

    # --- Sanity: genuine far stoppable yellow BEFORE stop line (Z=46m, line=16m) MUST still stop! ---
    ctl3 = Controller(cruise=8.33)
    ctl3.tl = dict(hist=deque(["green", "green", "yellow", "yellow"], maxlen=10), lost=0, col="green", d=None, meas=False, go=False, box=None)
    img[130:152, 316:324] = (14, 14, 14)
    cv2.circle(img, (320, 141), 3, (20, 230, 250), -1)
    live.update(color="yellow", Z=46.0)
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (260, 16.0))
    v_tl3, _ = ctl3._tl_logic(img, v=6.0, dt=C.DT, center=None, y_h=C.CY)
    assert ctl3.tl["col"] == "yellow" and ctl3.tl["go"] is False
    assert v_tl3 is not None


def test_stop9_sidewalk_waiting_passenger_does_not_trigger_false_aeb():
    """Waiting passenger on sidewalk at stop9 (Y=-4.79m, Kalman jitter dY=+0.71) must NOT trigger pre_stop_ped_aeb,
    while a genuine crossing pedestrian inside/approaching the corridor still triggers immediately."""
    C.OPTS.clear()
    C.OPTS.update(C.OPTS_DEFAULT, fsd_smooth=True, ped_far_gate=True, ped_static=True, adaptive_safety=True)
    ctl = Controller(cruise=8.33)
    ctl._adapt_risk = 0.0

    class WaitPax:
        Y, dY, Z, misses, box = -4.79, 0.71, 6.7, 0, (540, 220, 22, 58)
        st, appr_n, green = None, 8, 0.0

    hit, _, _ = ctl._ped_conflict(WaitPax(), v=4.4)
    assert hit is False

    class CrossingPed:
        Y, dY, Z, misses, box = -2.2, 1.3, 12.0, 0, (420, 210, 22, 58)
        st, appr_n, green = None, 4, 0.0

    hit_c, _, _ = ctl._ped_conflict(CrossingPed(), v=6.0)
    assert hit_c is True


def test_tl_fovea_gated_by_opt_and_model_presence(monkeypatch):
    C.OPTS.clear()
    C.OPTS.update(C.OPTS_DEFAULT, light_cls=True, fsd_smooth=True, tl_fovea=False)
    img = _make_day_road_img()
    assert dl_detector._tl_fovea_boxes(img, C.CY) == []

    C.OPTS["tl_fovea"] = True
    monkeypatch.setattr(dl_detector, "has_model", lambda sz: False)
    assert dl_detector._tl_fovea_boxes(img, C.CY) == []

    # tl_fovea='auto' skips 192x320 fovea when fine-tuned 384x640 already has >= 50% far-TL recall
    C.OPTS["tl_fovea"] = "auto"
    monkeypatch.setattr(dl_detector, "has_model", lambda sz: True)
    monkeypatch.setattr(dl_detector, "_fullframe_has_far_tl", lambda: True)
    called = {"n": 0}
    monkeypatch.setattr(dl_detector, "yolo_raw", lambda *a, **kw: (called.__setitem__("n", called["n"] + 1) or []))
    assert dl_detector._tl_fovea_boxes(img, C.CY) == []
    assert called["n"] == 0


# ---------------------------------------------------------------------------
# 3. Wet-Road Reflection Suppression & Night-Safe Pedestrian Filtering
# ---------------------------------------------------------------------------

def test_wet_reflection_suppression_drops_puddle_keeps_real_cars_and_peds():
    C.OPTS.clear()
    C.OPTS.update(C.OPTS_DEFAULT, wet_refl_supp=True)
    # Confirmed car at (260, 190, 90, 60), bottom edge yb=250
    car_real = (2, 0.82, (260, 190, 90, 60))
    # Low-conf puddle reflection directly beneath yb=250
    puddle_veh = (2, 0.42, (266, 246, 78, 38))
    puddle_ped = (0, 0.40, (285, 248, 28, 36))
    # Real closer car in front of a farther car: WIDER and higher confidence -> MUST keep!
    closer_car = (2, 0.78, (240, 240, 130, 75))
    # Real pedestrian stepping out beside the car -> MUST keep!
    side_ped = (0, 0.52, (365, 200, 24, 58))

    out = dl_detector._suppress_wet_reflections([car_real, puddle_veh, puddle_ped, closer_car, side_ped])
    assert car_real in out
    assert closer_car in out
    assert side_ped in out
    assert puddle_veh not in out
    assert puddle_ped not in out


def test_night_pedestrian_not_dropped_by_daytime_green_share(monkeypatch):
    """At night (or inside the ego corridor), YOLO pedestrians with green clothing/lighting must NOT be ignored."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        yolo_clean=True,
        fsd_smooth=True,
        ped_far_gate=True,
        tlight=False,
        mc=False,
    )
    night = _make_night_road_img()
    # Paint a green-tinted pedestrian patch inside corridor
    px, py, pw, ph = 308, 210, 24, 60
    night[py:py + ph, px:px + pw] = (30, 150, 30)  # bright green jacket

    monkeypatch.setattr(
        dl_detector, "detect_all",
        lambda im, cen, yh, fs: ([], [dict(box=(px, py, pw, ph), Z=12.0, Y=0.2, score=0.82, clipped=False)], []),
    )
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])

    ctl = Controller(cruise=8.0)
    for _ in range(5):
        _, acc = ctl.step(night, v=6.0, dt=C.DT)
    assert any(h for _, h, _, _ in ctl.dbg["ped_info"])
    assert acc < -0.5


# ---------------------------------------------------------------------------
# 4. Uncertainty-Aware & Visibility-Aware Adaptive Safety Control + FSD Comfort
# ---------------------------------------------------------------------------

def test_adaptive_safety_clear_day_zero_risk_vs_uncertain_adverse(monkeypatch):
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        fsd_smooth=True,
        adaptive_safety=True,
        tlight=False,
        peds=False,
        mc=False,
        acc_d0=8.5,
    )
    state = {"b_val": 0.16}

    class FakeWP:
        has_aux_seg = False
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            t = np.linspace(2.0, 16.0, 8)
            mu = np.stack([t, np.zeros_like(t)], axis=1)
            b = np.full((8, 2), state["b_val"], dtype=float)
            return dict(mu=mu, b=b, seg=None, aux_seg=None, crop_top=0.45, lat=None, ms=3.0, cmd=cmd)

    # 1. ClearNoon + normal wp_head_aux uncertainty (including brief corner b=0.52) -> adapt_risk == 0.0, full cruise
    state["b_val"] = 0.52
    ctl_clear = Controller(cruise=10.0)
    ctl_clear._wp = FakeWP()
    ctl_clear._wp_k, ctl_clear._wp_last, ctl_clear._wp_tstop = 0, None, 0.0
    day = _make_day_road_img()
    for _ in range(10):
        ctl_clear.step(day, v=8.0, dt=C.DT)
    assert ctl_clear.dbg["adapt_risk"] == pytest.approx(0.0, abs=1e-3)
    assert ctl_clear.dbg["v_tgt"] == pytest.approx(10.0, abs=0.05)

    # 2. High Laplace uncertainty (b=1.40) + dark night -> cruise tapers to ~76% (7.6 m/s)
    state["b_val"] = 1.40
    ctl_adv = Controller(cruise=10.0)
    ctl_adv._wp = FakeWP()
    ctl_adv._wp_k, ctl_adv._wp_last, ctl_adv._wp_tstop = 0, None, 0.0
    night = _make_night_road_img()
    for _ in range(30):
        ctl_adv.step(night, v=8.0, dt=C.DT)
    assert ctl_adv.dbg["adapt_risk"] >= 0.90
    assert 7.4 <= ctl_adv.dbg["v_tgt"] <= 8.0

    # 3. ACC headway expansion at same gap (Z=18.0 m, v=5.0 m/s):
    #    Clear: d_des = 8.5 + 1.8*5 = 17.5 m -> a_acc > 0
    #    Adverse (risk ~1.0): d_des = 10.0 + 2.1*5 = 20.5 m -> a_acc < -0.5!
    class FakeLead:
        Z, dZ, box, confirmed, hits = 18.0, 0.0, (290, 210, 60, 45), True, 20

    monkeypatch.setattr(ctl_clear.tracker, "lead", lambda: FakeLead())
    monkeypatch.setattr(ctl_adv.tracker, "lead", lambda: FakeLead())
    ctl_clear.step(day, v=5.0, dt=C.DT)
    ctl_adv.step(night, v=5.0, dt=C.DT)
    assert ctl_adv.dbg["a_acc"] < ctl_clear.dbg["a_acc"] - 0.5


def test_adaptive_pedestrian_yield_margin_and_jerk_tightening(monkeypatch):
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        yolo_clean=True,
        fsd_smooth=True,
        adaptive_safety=True,
        tlight=False,
        mc=False,
    )
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])

    def _run_ped(img):
        ctl = Controller(cruise=10.0)
        ctl._accel_prev = 0.0
        monkeypatch.setattr(
            dl_detector, "detect_all",
            lambda im, cen, yh, fs: ([], [dict(box=(308, 210, 24, 60), Z=10.5, Y=0.0, score=0.90, clipped=False)], []),
        )
        for _ in range(6):
            _, acc = ctl.step(img, v=5.5, dt=C.DT)
        return ctl.dbg["v_tgt"], acc, ctl.dbg["adapt_risk"]

    v_day, acc_day, r_day = _run_ped(_make_day_road_img())
    v_night, acc_night, r_night = _run_ped(_make_night_road_img())
    assert r_night > 0.7 > r_day
    assert v_night < v_day - 0.5  # larger pedestrian stopping buffer under low visibility!


def test_fsd_comfort_sync_external_accel_and_straight_micro_wobble():
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        fsd_smooth=True,
        adaptive_safety=True,
        tlight=False,
        peds=False,
        mc=False,
    )
    ctl = Controller(cruise=8.0)
    ctl.pid.i = 12.0
    ctl._accel_prev = -2.0
    ctl.sync_external_accel(-1.25, held=True)
    assert ctl.pid.i == 0.0 and ctl._accel_prev == 0.0

    # Launch from v=0.0 must be jerk-limited (no +5.8/+8.2 m/s^2 spike!)
    steer_seq = [0.025, -0.025, 0.025, -0.025, 0.025, -0.025]
    idx = {"i": 0}

    class WobbleWP:
        has_aux_seg = False
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            s = steer_seq[idx["i"] % len(steer_seq)]
            idx["i"] += 1
            t = np.linspace(2.0, 16.0, 8)
            # Small curvature producing ~s steer
            kap = math.tan(s) / C.WHEELBASE
            y = kap * t * (C.CAM_FWD + 0.5 * t)
            mu = np.stack([t, y], axis=1)
            return dict(mu=mu, b=np.full((8, 2), 0.15), seg=None, aux_seg=None, crop_top=0.45, lat=None, ms=3.0, cmd=cmd)

    ctl._wp = WobbleWP()
    ctl._wp_k, ctl._wp_last, ctl._wp_tstop = 0, None, 0.0
    day = _make_day_road_img()
    _, a0 = ctl.step(day, v=0.0, dt=C.DT)
    assert a0 <= 0.30  # smooth launch, zero spike!

    # Dead-straight micro-wobble smoothing damps <0.055 rad alternating jitter
    steers = []
    for _ in range(6):
        st, _ = ctl.step(day, v=6.0, dt=C.DT)
        steers.append(st)
    assert max(abs(s) for s in steers) < 0.022  # strictly damped below 0.025 input!


def test_proactive_corner_entry_prep_for_queued_turn():
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        fsd_smooth=True,
        adaptive_safety=False,
        tlight=False,
        peds=False,
        mc=False,
    )
    t = np.linspace(2.0, 16.0, 8)
    # Gentle upcoming bend with kap_prev ~ 0.022 (between 0.018 and 0.025)
    y = 0.011 * (t ** 2)
    mu_bend = np.stack([t, y], axis=1)

    class BendWP:
        has_aux_seg = False
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            return dict(mu=mu_bend, b=np.full((8, 2), 0.15), seg=None, aux_seg=None, crop_top=0.45, lat=None, ms=3.0, cmd=cmd)

    day = _make_day_road_img()
    ctl_s = Controller(cruise=10.0)
    ctl_s._wp = BendWP()
    ctl_s._wp_k, ctl_s._wp_last, ctl_s._wp_tstop = 0, None, 0.0
    ctl_s.step(day, v=8.0, dt=C.DT)

    ctl_l = Controller(cruise=10.0)
    ctl_l._wp = BendWP()
    ctl_l._wp_k, ctl_l._wp_last, ctl_l._wp_tstop = 0, None, 0.0
    ctl_l.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "L"}]}]})
    ctl_l.step(day, v=8.0, dt=C.DT)

    assert ctl_l.dbg["v_tgt"] < ctl_s.dbg["v_tgt"] - 0.5  # proactive corner-entry prep slowed earlier for queued L!


def test_wp_command_queue_multilap_wrap_and_side_vision_monitor(monkeypatch):
    label = {
        "legs": [
            {"junctions": [{"cmd": "L"}]},
            {"junctions": [{"cmd": "R"}]},
            {"junctions": [{"cmd": "S"}]},
        ]
    }
    q = WPCommandQueue(label)
    q.anchor_leg(3)
    assert q.leg == 0 and q.current_cmd() == "L"
    q.anchor_leg(4)
    assert q.leg == 1 and q.current_cmd() == "R"

    # DwellSideMonitor holds for door_pax / left_veh, releases after clear_s, and enforces max_extra_s cap
    fake_state = {"door": [(dl_detector.PERSON, 0.80, (180, 120, 60, 110))], "left": []}
    monkeypatch.setattr(
        dl_detector, "yolo_raw",
        lambda im, conf=None, size=None, classes=None: (
            fake_state["door"] if dl_detector.PERSON in classes else fake_state["left"]
        ),
    )
    mon = side_vision.DwellSideMonitor(every=1, clear_s=0.5, max_extra_s=2.0)
    img_side = np.zeros((270, 480, 3), dtype=np.uint8)
    veto, info = mon.step(img_side, img_side, dt=0.1, t_still=3.0, dwell_s=3.0)
    assert veto is True and info["veto_reason"] == "door_pax"

    # Clear passengers -> stays held for clear_s then releases
    fake_state["door"] = []
    for k in range(4):
        veto, _ = mon.step(img_side, img_side, dt=0.1, t_still=3.1 + 0.1 * k, dwell_s=3.0)
        assert veto is True
    veto, info = mon.step(img_side, img_side, dt=0.1, t_still=3.6, dwell_s=3.0)
    assert veto is False and info["veto_reason"] is None

    # Left passing car held, then capped at dwell_s + max_extra_s so bus never deadlocks
    fake_state["left"] = [(2, 0.85, (100, 100, 120, 80))]
    veto, info = mon.step(img_side, img_side, dt=0.1, t_still=4.0, dwell_s=3.0)
    assert veto is True and info["veto_reason"] == "left_veh"
    veto, _ = mon.step(img_side, img_side, dt=0.1, t_still=5.1, dwell_s=3.0)
    assert veto is False


# ---------------------------------------------------------------------------
# 5. V15 Forensic Regression Tests: lh_e Glare-Spike Immunity, S8 Raindrop Lead,
#    S2 Post-Crossing Release, Chatter Deadband, and Dry/Wet Corner Flow
# ---------------------------------------------------------------------------

def test_lh_e_wet_night_glare_spike_immunity_and_aux_corridor_guard():
    """Replays 04_MidRainyNight (s=116..125m) & 06_HardRainNight (s=146..156m) wet-night glare spikes:
    1. High lh_sd (0.28-0.35m) + sudden +1.14m lh_e jump + close right edge (d10=1.2m) MUST be rejected,
       blocking both wp_lat_assist and wp_mu from driving right into a parked car / curb.
    2. Kinematic sign-contradiction (steering right on straight road while lh_e jumps positive) is rejected.
    3. Active right-turn inside-curb climb (f_cmd < 0.65) triggers aux_guard=2 to widen onto asphalt,
       while a clean open right turn keeps aux_guard=0 (100% silent)."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        wp_lat_assist=True,
        wp_yellow_guard=True,
        fsd_smooth=True,
        adaptive_safety=True,
        tlight=False,
        peds=False,
        mc=False,
    )
    # 1. Straight wet-night road with right curb/parked car at Y = -1.25 m (d_right ~ 1.25 m)
    driv_narrow = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_narrow, y_left=2.6, y_right=-1.25)
    lane_str = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(lane_str, y_left=1.9, y_right=1.6)
    aux_narrow = _make_aux_seg_from_full(driv_narrow, lane_str, np.zeros_like(lane_str))

    # Wide open right-turn intersection asphalt (clean right turn -> guard stays silent!)
    driv_open_r = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_open_r, y_left=4.0, y_right=-7.5, x_near=4.5, x_far=25.0)
    aux_open_r = _make_aux_seg_from_full(driv_open_r, np.zeros_like(lane_str), np.zeros_like(lane_str))

    # Tight right-turn curb blocking the inside arc (asphalt starts left of Y = -0.8 m)
    driv_curb_r = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_curb_r, y_left=3.5, y_right=-0.8, x_near=4.5, x_far=25.0)
    aux_curb_r = _make_aux_seg_from_full(driv_curb_r, np.zeros_like(lane_str), np.zeros_like(lane_str))

    state = {"e": 0.02, "sd": 0.025, "wp_kap": 0.0, "seg": aux_narrow}

    class GlareWP:
        has_aux_seg = True
        has_unified_lat = True
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            t = np.linspace(2.0, 16.0, 8)
            y = state["wp_kap"] * t * (C.CAM_FWD + 0.5 * t)
            mu = np.stack([t, y], axis=1)
            b = np.full((8, 2), 0.25, dtype=float)
            lat = dict(e=state["e"], psi=0.0, W=3.5, sd_e=state["sd"], sd_psi=0.02, sd_W=0.1)
            return dict(mu=mu, b=b, seg=state["seg"], aux_seg=state["seg"], crop_top=0.45, lat=lat, ms=4.0, cmd=cmd)

    ctl = Controller(cruise=8.0)
    ctl._wp = GlareWP()
    ctl._wp_k, ctl._wp_last, ctl._wp_tstop = 0, None, 0.0
    night = _make_night_road_img()

    # Warm up cleanly on straight road
    for _ in range(5):
        ctl.step(night, v=5.0, dt=C.DT)
    assert ctl.dbg_r25["lh_w_sd"] == pytest.approx(1.0, abs=1e-3)
    assert ctl.dbg_r25["lh_glare_rej"] == 0

    # Inject MidRainyNight glare spike: lh_e=+1.14m, lh_sd=0.30m AND wp_mu swings right (-0.22 rad)
    state.update(e=1.14, sd=0.30, wp_kap=math.tan(-0.22) / C.WHEELBASE)
    for _ in range(8):
        st, _ = ctl.step(night, v=4.0, dt=C.DT)
        assert st >= -0.02  # MUST NOT steer right into the parked Mini Cooper / right curb!
    assert ctl.dbg_r25["lh_w_sd"] == 0.0
    assert ctl.dbg_r25["lh_glare_rej"] == 1
    assert ctl.dbg_r25["wp_assist"] == 0.0
    assert ctl.dbg_r25["aux_guard"] == 1

    # 2. Kinematic sign contradiction: steering right (-0.15) on straight road while lh_e jumps +0.55m with low sd=0.05
    ctl2 = Controller(cruise=8.0)
    ctl2.t_run = 1.0
    ctl2.steer_prev = -0.15
    ctl2._lh_filt_e, ctl2._lh_filt_psi, ctl2._lh_filt_t = 0.0, 0.0, 0.95
    lh_f, w_sd, rej = ctl2._filter_lat_head(
        dict(e=0.55, psi=0.0, W=3.5, sd_e=0.05), v=4.0, dt=C.DT, in_jx=False, wp_in_turn=False, d_right_near=3.0
    )
    assert rej is True and abs(lh_f["e"]) < 0.05 and w_sd < 0.35

    # 3. Active right-turn guard: silent on open intersection, widens arc when inside curb blocks corridor
    ctl3 = Controller(cruise=8.0)
    ctl3._wp = GlareWP()
    ctl3._wp_k, ctl3._wp_last, ctl3._wp_tstop = 0, None, 0.0
    ctl3.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "R"}]}]})
    ctl3.wp_nav._in_jx = True
    state.update(e=0.1, sd=0.03, wp_kap=math.tan(-0.36) / C.WHEELBASE, seg=aux_open_r)
    ctl3.step(night, v=3.8, dt=C.DT)
    assert ctl3.dbg_r25["aux_guard"] == 0  # open right turn untouched!

    ctl3.wp_nav._in_jx = True
    state.update(seg=aux_curb_r)
    ctl3.steer_prev = -0.30
    st_curb, _ = ctl3.step(night, v=3.8, dt=C.DT)
    assert ctl3.dbg_r25["aux_guard"] == 2  # curb-climb guard activated and widened arc!
    assert st_curb > -0.34


def test_s8_heavy_rain_lead_vehicle_lat_capture_and_raindrop_persistence(monkeypatch):
    """Replays 05_HardRainNoon S8 failure:
    1. Off-center/curved ego-lane lead car at |lat|=1.20m is captured as ego-lane vehicle (not dropped to occ!),
       while a right-curb S3 parked van at |lat|=2.15m remains an adjacent occluder.
    2. Confirmed close lead car (Z=5.8m, v=5.0 m/s) persists and brakes hard across 18 frames (0.90s) of
       raindrop YOLO dropout (veh_n=0), then cleanly releases after >=0.75s at full standstill (v=0)."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        yolo_clean=True,
        fsd_smooth=True,
        adaptive_safety=True,
        lead_yolo_gate=True,
        acc_d0=8.5,
        tlight=False,
        peds=False,
        mc=False,
    )
    img = _make_day_road_img()
    # Build YOLO boxes at Z=12.0 m (yb = CY + F*H/12 = 180 + 80 = 260):
    # (a) S8 lead car slightly off-center at lat = -1.20 m -> xc = CX - (-1.20)*F/12 = 352 px
    # (b) S3 parked van on right curb at lat = -2.15 m -> xc = CX - (-2.15)*F/12 = 377 px
    box_s8 = (322, 210, 60, 50)   # center x = 352 -> lat = -1.20 m
    box_s3 = (347, 200, 60, 60)   # center x = 377 -> lat = -2.14 m
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [
        (2, 0.85, box_s8),
        (7, 0.85, box_s3),
    ])
    vdets, _, occ = dl_detector.detect_all(img, np.zeros(3), C.CY, None)
    assert len(vdets) == 1 and vdets[0]["box"] == box_s8
    assert len(occ) == 1 and occ[0]["box"] == box_s3

    # Stage 2: Close S8 lead car at Z=7.0 -> 5.8 m, then 18 frames (0.90 s) of complete raindrop YOLO dropout
    live_veh = {"dets": []}
    monkeypatch.setattr(dl_detector, "detect_all", lambda im, cen, yh, fs: (list(live_veh["dets"]), [], []))
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])

    ctl = Controller(cruise=8.33)
    # Feed 6 confirmed closing frames (Z: 8.5 -> 6.0 m at v=5.0 m/s -> stopped lead car!)
    for k in range(6):
        z_now = 8.5 - 0.5 * k
        h_px = int(round(1.5 * C.F / z_now))
        w_px = int(round(1.8 * C.F / z_now))
        yb = min(C.IMG_H - 2, int(round(C.CY + C.F * C.CAM_H / z_now)))
        live_veh["dets"] = [dict(box=(C.CX - w_px // 2, yb - h_px, w_px, h_px), Z_ground=z_now, clipped=False, mc_up=True, score=0.88)]
        _, acc = ctl.step(img, v=5.0, dt=C.DT)
    assert ctl.dbg["lead"] is not None

    # Now raindrops blind YOLO completely (0 vehicle detections) for 18 frames (0.90 s) while bus slows 4.5 -> 1.5 m/s!
    live_veh["dets"] = []
    for k in range(18):
        v_sim = max(1.2, 4.5 - 0.18 * k)
        _, acc = ctl.step(img, v=v_sim, dt=C.DT)
        assert ctl.dbg["lead"] is not None, f"lead dropped prematurely on raindrop miss {k}"
        assert acc < -1.8, f"brake released prematurely on miss {k}: acc={acc}"

    # Once bus reaches standstill (v=0.0) with empty road ahead for 16 frames (0.80 s), lead cleanly releases (no stall!)
    for _ in range(16):
        ctl.step(img, v=0.0, dt=C.DT)
    assert ctl.dbg["lead"] is None


def test_rain_night_ped_persistence_and_s2_post_crossing_release(monkeypatch):
    """Verifies:
    1. Dark/low-vis near-corridor ped at conf=0.28 is detected (sidewalk conf=0.28 still rejected; ClearNoon stays 0.38).
    2. S2 HardRainNoon exiting pedestrian (Y=+1.45m, dY=+1.8 m/s at Z=5.5m) clears within <= 1.2s (not frozen 3.0s!).
    3. S2 ClearNight ped_unseen_release anti-resurrection latch prevents 2cm Z drift from re-triggering ghost ped brake.
    4. Immediate release once clearly past (|Y| > 3.2m moving away)."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        det_conf_ped=0.38,
        yolo_clean=True,
        fsd_smooth=True,
        adaptive_safety=True,
        ped_bearing_y=True,
        ped_blind_hold=True,
        ped_unseen_release=True,
        yield_latch=True,
        tlight=False,
        mc=False,
    )
    night = _make_night_road_img()
    day = _make_day_road_img()
    # Pedestrian box at Z=10.0m (yb=180+96=276), h=54px (~1.7m):
    # near-corridor (Y=0.4m -> x=298) vs sidewalk (Y=3.8m -> x=190), both score=0.28
    box_corr = (298, 222, 18, 54)
    box_sw = (190, 222, 18, 54)
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [
        (0, 0.28, box_corr),
        (0, 0.28, box_sw),
    ])
    _, peds_night, _ = dl_detector.detect_all(night, np.zeros(3), C.CY, None)
    _, peds_day, _ = dl_detector.detect_all(day, np.zeros(3), C.CY, None)
    assert len(peds_night) == 1 and peds_night[0]["box"] == box_corr  # dark near-corridor recovered, sidewalk rejected!
    assert len(peds_day) == 0                                          # ClearNoon keeps strict 0.38!

    # 2. S2 exiting pedestrian (HardRainNoon t=423.0..426.8): crosses Y=-0.1 -> +1.5m at ~1.8 m/s, then leaves FOV
    live_peds = {"dets": []}
    monkeypatch.setattr(dl_detector, "detect_all", lambda im, cen, yh, fs: ([], list(live_peds["dets"]), []))
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])

    ctl = Controller(cruise=8.33)
    for k in range(18):
        y_ped = -0.10 + 0.095 * k  # crosses from -0.10 to +1.52 m at +1.9 m/s over 0.90 s
        live_peds["dets"] = [dict(box=(260, 200, 24, 90), Z=5.6, Y=y_ped, score=0.80, clipped=False)]
        ctl.step(night, v=max(0.0, 4.0 - 0.35 * k), dt=C.DT)
    assert any(h for _, h, _, _ in ctl.dbg["ped_info"])

    # Pedestrian exits camera FOV -> MUST release cleanly within 24 frames (1.2 s), NOT linger 60 frames (3.0 s)!
    live_peds["dets"] = []
    still_held_after_1200ms = False
    for k in range(24):
        ctl.step(night, v=0.0, dt=C.DT)
        if k == 23:
            still_held_after_1200ms = any(h for _, h, _, _ in ctl.dbg["ped_info"])
    assert still_held_after_1200ms is False

    # 3. ClearNight anti-resurrection latch: track unseen >=0.6s at Z=6.1m releases, then Z drifts to 5.95m -> stays False!
    ctl2 = Controller(cruise=8.33)
    for k in range(6):
        live_peds["dets"] = [dict(box=(310, 200, 22, 85), Z=6.15, Y=0.25, score=0.85, clipped=False)]
        ctl2.step(night, v=0.0, dt=C.DT)
    live_peds["dets"] = []
    for _ in range(13):  # 0.65 s unseen at Z=6.15m > BLIND_Z+0.5=5.94m -> released & latched
        ctl2.step(night, v=0.0, dt=C.DT)
    assert not any(h for _, h, _, _ in ctl2.dbg["ped_info"])
    for t_trk in ctl2.peds.tracks:
        t_trk.kf.statePost[0, 0] = 5.90  # tiny drift below 5.94 m must NEVER resurrect the ghost track!
    ctl2.step(night, v=0.0, dt=C.DT)
    assert not any(h for _, h, _, _ in ctl2.dbg["ped_info"])


def test_fsd_chatter_hysteresis_deadband_and_zero_aeb_delay(monkeypatch):
    """Verifies:
    1. Approaching a RED traffic light coasts cleanly instead of micro-tapping throttle.
    2. Immediately after braking, tiny positive PID demand holds coast (accel==0.0) to eliminate chatter switches.
    3. Emergency pedestrian / lead AEB bypasses ALL deadbands on the VERY FIRST TICK after throttle."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        yolo_clean=True,
        fsd_smooth=True,
        adaptive_safety=False,
        tlight=True,
        light_cls=True,
        tl_fovea=False,
        mc=False,
    )
    day = _make_day_road_img()
    monkeypatch.setattr(dl_detector, "detect_all", lambda im, cen, yh, fs: ([], [], []))
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])

    # 1. Active RED traffic light approach (d=8m -> v_tl ~ 4.5 m/s, ego v=3.6 m/s) must coast (0.0), NOT tap gas!
    ctl_tl = Controller(cruise=8.33)
    ctl_tl.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=8.0, meas=True, go=False, box=None)
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (280, 8.0))
    img_tl, box_tl = _make_tl_patch("day_red")
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(dl_detector, "tl_boxes", lambda im, y_h=C.CY: [
        dict(box=box_tl, score=0.88, color="red", Z=36.0, p_cls=0.98)
    ])
    _, acc_tl = ctl_tl.step(img_tl, v=3.6, dt=C.DT)
    assert acc_tl <= 0.0  # ZERO throttle tap while coasting to a red light!

    # 2. Post-brake coast deadband: right after braking, small positive PID request (v_tgt - v = 0.25 m/s) coasts at 0.0
    C.OPTS["tlight"] = False
    ctl_c = Controller(cruise=5.0)
    ctl_c.t_run = 10.0
    ctl_c._last_brk_t = 9.7
    ctl_c._accel_prev = 0.0
    _, acc_coast = ctl_c.step(day, v=2.75, dt=C.DT)  # v_tgt=3.0 (lane_lost on flat synthetic img) -> v_tgt - v = 0.25 m/s
    assert acc_coast == 0.0

    # 3. Emergency AEB immunity right after throttle: sudden close pedestrian at Z=5.8m slams emergency brake immediately!
    ctl_em = Controller(cruise=8.33)
    ctl_em.t_run = 10.0
    ctl_em._last_thr_t = 9.95
    ctl_em._accel_prev = 1.0
    monkeypatch.setattr(
        dl_detector, "detect_all",
        lambda im, cen, yh, fs: ([], [dict(box=(308, 210, 24, 85), Z=5.8, Y=0.0, score=0.92, clipped=False)], []),
    )
    for _ in range(3):
        _, acc_em = ctl_em.step(day, v=6.5, dt=C.DT)
    assert acc_em <= -4.5  # zero delay on emergency pedestrian AEB!


def test_dry_vs_wet_corner_speed_and_exact_circle_pure_pursuit():
    """Verifies exact rigid-body circle curvature reduces sharp-turn oversteer while preserving straight tracking,
    and dry ClearNoon corners flow faster (16+ km/h) than conservative wet/night corners (~13.5-14.5 km/h)."""
    # 1. Exact circle denominator reduces sharp-turn oversteer vs small-angle formula, identical on straight
    t = np.linspace(2.0, 14.0, 8)
    mu_sharp = np.stack([t, 0.70 * t], axis=1)
    st_exact = wphead.wp_pure_pursuit(mu_sharp, v=4.0, max_steer_l=1.0, max_steer_r=1.0)
    # Small-angle formula without +0.5*y_c^2 would produce a noticeably steeper steer
    x_c, y_c = 5.0 / math.hypot(1.0, 0.70), (5.0 * 0.70) / math.hypot(1.0, 0.70)
    st_old = math.atan(C.WHEELBASE * (y_c / (x_c * (C.CAM_FWD + 0.5 * x_c))))
    assert st_exact < st_old - 0.02

    # 2. Dry ClearNoon corner speed vs adverse night corner speed
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        fsd_smooth=True,
        adaptive_safety=True,
        tlight=False,
        peds=False,
        mc=False,
    )
    mu_turn = np.stack([t, 0.032 * (t ** 2)], axis=1)

    class TurnWP:
        has_aux_seg = False
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            return dict(mu=mu_turn, b=np.full((8, 2), 0.16), seg=None, aux_seg=None, crop_top=0.45, lat=None, ms=3.0, cmd=cmd)

    day = _make_day_road_img()
    night = _make_night_road_img()

    ctl_dry = Controller(cruise=10.0)
    ctl_dry._wp = TurnWP()
    ctl_dry._wp_k, ctl_dry._wp_last, ctl_dry._wp_tstop = 0, None, 0.0
    for _ in range(15):
        ctl_dry.step(day, v=5.0, dt=C.DT)

    ctl_wet = Controller(cruise=10.0)
    ctl_wet._wp = TurnWP()
    ctl_wet._wp_k, ctl_wet._wp_last, ctl_wet._wp_tstop = 0, None, 0.0
    for _ in range(30):
        ctl_wet.step(night, v=5.0, dt=C.DT)

    assert ctl_dry.dbg["v_tgt"] >= 4.55               # >= 16.4 km/h smooth dry corner flow!
    assert ctl_wet.dbg["v_tgt"] <= ctl_dry.dbg["v_tgt"] - 0.55  # night/wet safely slower (~2+ km/h margin)!


# ---------------------------------------------------------------------------
# 6. User Visual Audit (#111): cls 9/10 TL Split, Korean RTOR, stop8 Priority,
#    stop9->stop1 cmd=R Deduplication, and Sign-as-Person FP Elimination
# ---------------------------------------------------------------------------

def test_vehicle_tl_vs_ped_tl_separation_and_viz_labels(monkeypatch):
    """Class 9 (vehicle_tl) accepts ONLY high overhead vertical 3-lamp signals above horizon;
    Class 10 (ped_tl) accepts ONLY low eye-level crosswalk signals; waist-height buttons are rejected;
    viz_all emits distinct VEH_TL (kind='tl') and PED_TL (kind='ped_tl') items."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=False,
        fsd_smooth=True,
        tl_fovea=False,
        ped_tl=True,
    )
    img = _make_day_road_img()
    # Overhead 3-lamp RED vehicle TL (yc=138 < y_h-4, ar=36/14=2.57)
    veh_box = (300, 120, 14, 36)
    img[120:156, 300:314] = (28, 28, 28)
    cv2.circle(img, (307, 127), 4, (20, 20, 245), -1)
    # Eye-level GREEN crosswalk ped_tl (yc=183, ar=1.0)
    ped_box = (430, 174, 18, 18)
    img[174:192, 430:448] = (20, 20, 20)
    cv2.circle(img, (439, 183), 4, (30, 245, 30), -1)
    # Waist-height pushbutton (yc=227) & misclassified eye-level square box tagged cls 9 -> MUST be rejected!
    btn_box = (430, 220, 10, 14)

    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [
        (dl_detector.TRAFFIC_LIGHT, 0.90, veh_box),
        (dl_detector.TRAFFIC_LIGHT, 0.85, ped_box),   # misclassified eye-level ped box as cls 9
        (dl_detector.TRAFFIC_LIGHT, 0.85, btn_box),   # waist-height button as cls 9
        (dl_detector.PED_LIGHT, 0.82, ped_box),
        (dl_detector.PED_LIGHT, 0.75, btn_box),       # too low for crosswalk ped_tl
    ])
    dl_detector._last_tl_boxes.clear()
    dl_detector._last_ped_tl_boxes.clear()

    v_tl = dl_detector.detect_tl_yolo(img, C.CY, already_active=False)
    assert v_tl is not None and v_tl["box"] == veh_box and v_tl["color"] == "red"

    p_tl = dl_detector.detect_ped_tl_yolo(img, C.CY)
    assert p_tl is not None and p_tl["box"] == ped_box and p_tl["color"] == "green"

    viz = dl_detector.viz_all(img, np.zeros(3), C.CY)
    veh_viz = [d for d in viz if d["kind"] == "tl"]
    ped_viz = [d for d in viz if d["kind"] == "ped_tl"]
    assert len(veh_viz) == 1 and veh_viz[0]["cls"] == "VEH_TL" and veh_viz[0]["color"] == "red"
    assert len(ped_viz) == 1 and ped_viz[0]["cls"] == "PED_TL" and ped_viz[0]["color"] == "green"

    # Unlit CARLA Town10HD static ped_tl mesh yields color=None (viz color='off')
    img[174:192, 430:448] = (24, 24, 24)
    dl_detector._last_ped_tl_boxes.clear()
    p_unlit = dl_detector.detect_ped_tl_yolo(img, C.CY)
    assert p_unlit is not None and p_unlit["color"] is None


def test_korean_rtor_state_machine_and_sl_obeys_vehicle_tl_only(monkeypatch):
    """2026 Korean Road Traffic Act [Schedule 2] Strict RTOR:
    1. S / L obey vehicle_tl ONLY (never stop for ped_tl; never RTOR on vehicle RED).
    2. R + vehicle RED + ped_tl RED + no ped -> MANDATORY full stop (no rolling pass!), PAUSE_PED_RED >= 1.55s -> GO_AFTER_PAUSE.
    3. R + vehicle RED + ped_tl GREEN + pedestrian in crosswalk -> HOLD_PED until clear, then 3.05s pause -> GO_AFTER_3S.
    4. R + vehicle RED + ped_tl unknown (unlit CARLA) + no ped -> mandatory 3.05s pause (not aborted early by tl_noev_s=2.5!) -> GO_AFTER_3S."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        tl_noev_s=2.5,
        tl_hold_max_s=55.0,
        ped_tl=True,
        rtor_kr=True,
        mc=False,
    )
    img, veh_box = _make_tl_patch("day_red")
    ped_box = (430, 174, 18, 18)
    state = {"veh_col": "red", "ped_col": "red", "veh_on": True}
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda im, y_h=C.CY, already_active=False: (
            dict(color=state["veh_col"], box=veh_box, Z=30.0, score=0.90, p_cls=0.98) if state["veh_on"] else None
        ),
    )
    monkeypatch.setattr(
        dl_detector, "detect_ped_tl_yolo",
        lambda im, y_h=C.CY: dict(color=state["ped_col"], box=ped_box, Z=18.0, score=0.85, p_cls=0.95),
    )
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (295, 2.0))

    # 1a. Straight / Left with vehicle GREEN + ped_tl RED -> MUST NOT stop!
    state.update(veh_col="green", ped_col="red", veh_on=True)
    for cmd in ("S", "L"):
        ctl = Controller(cruise=8.33)
        ctl.tl = dict(hist=deque(maxlen=10), lost=0, col=None, d=None, meas=False, go=False, box=None)
        ctl.dbg_r25["wp_cmd"] = cmd
        for _ in range(5):
            v_tl, _ = ctl._tl_logic(img, 5.0, C.DT, None, C.CY)
        assert v_tl is None and ctl.tl["ped_col"] == "red" and ctl.tl["rtor_state"] is None

    # 1b. Straight / Left with vehicle RED + ped_tl RED -> MUST stop (no RTOR for S/L!)
    state.update(veh_col="red", ped_col="red", veh_on=True)
    for cmd in ("S", "L"):
        ctl = Controller(cruise=8.33)
        ctl.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=2.0, meas=True, go=False, box=None)
        ctl.dbg_r25["wp_cmd"] = cmd
        for _ in range(4):
            v_tl, _ = ctl._tl_logic(img, 0.0, C.DT, None, C.CY)
        assert v_tl == 0.0 and ctl.tl["rtor_state"] is None

    # 2. Strict 2026 RTOR: R + vehicle RED + ped_tl RED + no ped -> MUST stop first (no rolling pass!), then 1.55s PAUSE_PED_RED -> GO_AFTER_PAUSE!
    ctl_r1 = Controller(cruise=8.33)
    ctl_r1.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=2.0, meas=True, go=False, box=None)
    ctl_r1.dbg_r25["wp_cmd"] = "R"
    # While still moving (v=3.0 m/s): MUST command stop (never rolling GO_PED_RED!) and keep pause at 0.0
    for _ in range(4):
        v_tl, _ = ctl_r1._tl_logic(img, 3.0, C.DT, None, C.CY)
    assert v_tl is not None and ctl_r1.tl["rtor_state"] == "PAUSE_PED_RED"
    assert ctl_r1.tl["rtor_pause_s"] == 0.0
    # Once stopped (v=0.0): holds for 30 ticks (1.50s < 1.55s), releases on tick 31 (1.55s) -> GO_AFTER_PAUSE!
    ctl_r1.tl["d"] = 2.0
    for k in range(30):
        v_tl, _ = ctl_r1._tl_logic(img, 0.0, C.DT, None, C.CY)
        assert v_tl == 0.0 and ctl_r1.tl["rtor_state"] == "PAUSE_PED_RED", f"released early at tick {k}"
    v_go_pr, a_go_pr = ctl_r1._tl_logic(img, 0.0, C.DT, None, C.CY)
    assert v_go_pr is None and a_go_pr is None
    assert ctl_r1.tl["rtor_state"] == "GO_AFTER_PAUSE" and ctl_r1.tl["rtor_pause_s"] >= 1.55
    assert ctl_r1.dbg_r25["tl_rtor_state"] == "GO_AFTER_PAUSE"
    assert ctl_r1.dbg_r25["tl_rtor_target_s"] == 1.55

    # 3. Right turn + vehicle RED + ped_tl GREEN + pedestrian in crosswalk -> HOLD_PED, then 3.05s pause after clear
    state.update(veh_col="red", ped_col="green", veh_on=True)
    ctl_r2 = Controller(cruise=8.33)
    ctl_r2.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=2.0, meas=True, go=False, box=None)
    ctl_r2.dbg_r25["wp_cmd"] = "R"

    class _PedTrack:
        Z, Y, dY, misses, released = 9.0, -0.5, 1.2, 0, False

    ped_active = {"on": True}
    monkeypatch.setattr(ctl_r2.peds, "confirmed", lambda: [_PedTrack()] if ped_active["on"] else [])
    for _ in range(80):  # 4.0s while ped is crossing -> MUST stay held with rtor_pause_s == 0!
        v_tl, _ = ctl_r2._tl_logic(img, 0.0, C.DT, None, C.CY)
        assert v_tl == 0.0
    assert ctl_r2.tl["rtor_state"] == "HOLD_PED" and ctl_r2.tl["rtor_pause_s"] == 0.0

    # Crosswalk clears -> holds for 60 ticks (3.00s < 3.05s), releases on tick 61 (3.05s)!
    ped_active["on"] = False
    for k in range(60):
        v_tl, _ = ctl_r2._tl_logic(img, 0.0, C.DT, None, C.CY)
        assert v_tl == 0.0 and ctl_r2.tl["rtor_state"] == "PAUSE_3S", f"released early at tick {k}"
    v_go, a_go = ctl_r2._tl_logic(img, 0.0, C.DT, None, C.CY)
    assert v_go is None and a_go is None
    assert ctl_r2.tl["rtor_state"] == "GO_AFTER_3S" and ctl_r2.tl["rtor_pause_s"] >= 3.0

    # 4. Unlit CARLA ped_tl (None) + overhead lamp dips out at stop line -> tl_noev_s=2.5 MUST NOT release before 3.05s!
    state.update(veh_col="red", ped_col=None, veh_on=False)
    ctl_r3 = Controller(cruise=8.33)
    ctl_r3.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=2.0, meas=True, go=False, box=None)
    ctl_r3.dbg_r25["wp_cmd"] = "R"
    for k in range(60):  # includes passing 2.5s (tick 50) without overhead lamp evidence!
        v_tl, _ = ctl_r3._tl_logic(img, 0.0, C.DT, None, C.CY)
        assert v_tl == 0.0 and ctl_r3.tl["rtor_state"] == "PAUSE_3S", f"noev aborted pause at tick {k}"
    v_go3, _ = ctl_r3._tl_logic(img, 0.0, C.DT, None, C.CY)
    assert v_go3 is None and ctl_r3.tl["rtor_state"] == "GO_AFTER_3S"


def test_stop8_boarding_priority_over_red_tl_then_departure_rtor(monkeypatch):
    """Approaching stop8 (bus stop at 2.3m right at red tl_id=18 stop line 1.9m):
    1. Yields TL braking (stop_dock_prio=True) so bus docks cleanly at stop8 & boards passengers first.
    2. Farther bus stop BEYOND an imminent red stop line (d_dock=14m, d_tl=2m) does NOT override the red light.
    3. After DWELL (sync_external_accel held=True), stop_dock_prio turns off immediately so departure applies RTOR."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        ped_tl=True,
        rtor_kr=True,
        stop_dock_tl_prio=True,
        mc=False,
    )
    img, veh_box = _make_tl_patch("day_red")
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda im, y_h=C.CY, already_active=False: dict(color="red", box=veh_box, Z=30.0, score=0.90, p_cls=0.98),
    )
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda im, y_h=C.CY: None)
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: None)

    # 1. stop8 imminent (2.3m) right at red TL stop line (1.9m) -> stop_dock_prio yields TL stop!
    ctl = Controller(cruise=8.33)
    ctl.odo = 1523.4
    ctl.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=1.9, meas=True, go=False, box=None)
    ctl.dbg["stop_right_det"] = dict(dist_m=2.3, conf=1.0)
    ctl.dbg_r25["wp_cmd"] = "R"
    v_tl, a_tl = ctl._tl_logic(img, 1.5, C.DT, None, C.CY)
    assert v_tl is None and a_tl is None
    assert ctl.tl["stop_dock_prio"] is True and ctl.dbg_r25["tl_stop_dock_prio"] == 1

    # 2. Bus stop BEYOND red stop line (d_dock=14m, d_tl=2.0m) -> MUST STOP at red light!
    ctl.dbg["stop_right_det"] = None
    ctl.dbg["stop_front_det"] = dict(dist_m=14.0, conf=0.95)
    ctl.tl["d"] = 2.0
    ctl.dbg_r25["wp_cmd"] = "S"
    v_tl2, _ = ctl._tl_logic(img, 2.5, C.DT, None, C.CY)
    assert v_tl2 is not None and ctl.tl["stop_dock_prio"] is False

    # 3. After DWELL at stop8 (sync_external_accel held=True), departure immediately enters RTOR (no re-deferral!)
    ctl.odo = 1525.2
    ctl.dbg["stop_right_det"] = dict(dist_m=0.3, conf=1.0)
    ctl.dbg["stop_front_det"] = None
    ctl.sync_external_accel(-1.25, held=True)
    ctl.dbg_r25["wp_cmd"] = "R"
    ctl.tl["d"] = 1.5
    v_dep, _ = ctl._tl_logic(img, 0.0, C.DT, None, C.CY)
    assert ctl.tl["stop_dock_prio"] is False
    assert v_dep == 0.0 and ctl.tl["rtor_state"] == "PAUSE_3S"


def test_wp_command_queue_stop9_to_stop1_deduplicates_consecutive_s():
    """Route9 Leg 8 (stop9->stop1) has consecutive ['S','S','R','S'] sub-junctions that emit a single nh_on pulse;
    WPCommandQueue must deduplicate adjacent 'S' so cmd becomes 'R' BEFORE the s=1714.9m tl_id=10 stop line."""
    label = {
        "legs": [
            {"to": "stop1", "junctions": [{"cmd": "S"}, {"cmd": "S"}, {"cmd": "R"}, {"cmd": "S"}]},
            {"to": "stop4", "junctions": [{"cmd": "L"}, {"cmd": "R"}, {"cmd": "L"}]},
        ]
    }
    q = WPCommandQueue(label, off_hold_s=0.6)
    assert q.leg_cmds[0] == ["S", "R", "S"]
    assert q.leg_cmds[1] == ["L", "R", "L"]  # distinct L/R sequences untouched!

    q.anchor_leg(0, odo=1655.3)
    assert q.current_cmd() == "S"
    # Replay single nh_on pulse at s=1671..1700m, then nh_on=False for 0.65s at s=1700..1703m -> advances to 'R'!
    for k in range(30):
        assert q.step(True, dt=0.1, turning=False, v=6.0, odo=1671.0 + 0.9 * k, steer=0.0) == "S"
    for k in range(5):
        assert q.step(False, dt=0.1, turning=False, v=5.0, odo=1700.5 + 0.5 * k, steer=0.0) == "S"
    assert q.step(False, dt=0.15, turning=False, v=5.0, odo=1703.2, steer=0.0) == "R"


def test_sign_as_person_fp_rejected_while_real_peds_preserved(monkeypatch):
    """Eliminates road-sign / YIELD-plaque / thin-pole / distant-clutter PED FPs in BOTH detect_all and viz_all
    while preserving 100% of real crossing (day + dark-rain) and bus-stop waiting pedestrians."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        det_conf_ped=0.38,
        fsd_smooth=True,
        ped_sign_filter=True,
    )
    day = _make_day_road_img()
    # 1. YIELD / neon-green crosswalk pole sign at Z=19.6m, |lat|=2.6m (xc=362, yb=229 -> Z=19.6m, h=28 -> h_m=1.7m)
    sign_box = (357, 201, 10, 28)
    day[201:229, 357:367] = (45, 45, 45)
    day[207:223, 358:366] = (35, 225, 65)  # bright neon-green crosswalk-sign plaque
    # 2. Thin metal street-lamp pole at Z=18.1m, |lat|=2.8m (xc=370, w/h = 5/30 = 0.167 < 0.22)
    pole_box = (368, 203, 5, 30)
    # 3. Distant low-conf off-road clutter at Z=40m (yb=204 -> r=24 -> Z=40m, score=0.40 < 0.50, |lat|=3.5m)
    far_fp_box = (345, 190, 6, 14)
    # 4. Real bus-stop waiting passenger in natural clothing at Z=20m, |lat|=3.4m, score=0.75 (xc=375, h=28, w=10)
    pax_box = (370, 200, 10, 28)
    day[200:228, 370:380] = (50, 58, 52)  # dark muted jacket/pants
    # 5. Real crossing pedestrian inside ego corridor at Z=12m, |lat|=0.4m, score=0.62
    cross_box = (302, 215, 18, 45)
    day[215:260, 302:320] = (40, 40, 180)  # red jacket upper body + dark trousers lower body
    day[238:260, 302:320] = (35, 35, 40)

    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [
        (dl_detector.PERSON, 0.42, sign_box),
        (dl_detector.PERSON, 0.45, pole_box),
        (dl_detector.PERSON, 0.40, far_fp_box),
        (dl_detector.PERSON, 0.75, pax_box),
        (dl_detector.PERSON, 0.62, cross_box),
    ])
    _, peds_det, _ = dl_detector.detect_all(day, np.zeros(3), C.CY, None)
    det_boxes = {p["box"] for p in peds_det}
    assert sign_box not in det_boxes
    assert pole_box not in det_boxes
    assert far_fp_box not in det_boxes
    assert pax_box in det_boxes
    assert cross_box in det_boxes

    viz_peds = {d["box"] for d in dl_detector.viz_all(day, np.zeros(3), C.CY) if d["kind"] == "ped"}
    assert sign_box not in viz_peds
    assert pole_box not in viz_peds
    assert far_fp_box not in viz_peds
    assert pax_box in viz_peds
    assert cross_box in viz_peds


def test_phase2_hardrain_curb_escape_rturn_no_flatten_and_lturn_red_straight(monkeypatch):
    """Replays all 3 Phase 2 Batch 1 CARLA forensic findings:
    1. HardRainNight stop3 depart (s=238..245m): when right curb is tight (d10=0.2m / None & lh_e=-0.9m) with no
       close yellow line on the left, hold_yel_l / hold_jx_l / Guard 3 MUST NOT pin steer at 0.0 / +0.03!
    2. HardRainNoon 90-deg right-turn apex (s=324..327m): Guard 1 & Guard 2 MUST NEVER flatten an active
       right turn (cmd=='R', steer=-0.37) to 0.000 rad even when aux_seg is degraded by heavy rain!
    3. MidRainyNight tl_id=16 red-light approach (s=1295..1298m): cmd=='L' approaching active RED stop line
       caps pre-stop left steering <= +0.08 rad so the bus stops straight instead of pre-cranking +0.31 rad."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        wp_lat_assist=True,
        wp_yellow_guard=True,
        fsd_smooth=True,
        adaptive_safety=True,
        tlight=False,
        peds=False,
        mc=False,
    )
    night = _make_night_road_img()
    # Narrow curb-pinched road (asphalt stops at Y=-0.3m on right)
    driv_pinch = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_pinch, y_left=4.5, y_right=-0.3, x_near=4.5, x_far=25.0)
    aux_pinch = _make_aux_seg_from_full(driv_pinch, np.zeros_like(driv_pinch), np.zeros_like(driv_pinch))

    # Straight-ahead intersection asphalt strip (mimics HardRainNoon apex where right turn leaves FOV)
    driv_apex = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_apex, y_left=2.5, y_right=-0.9, x_near=4.5, x_far=25.0)
    aux_apex = _make_aux_seg_from_full(driv_apex, np.zeros_like(driv_apex), np.zeros_like(driv_apex))

    state = {"wp_kap": 0.0, "e": -0.9, "sd": 0.25, "seg": aux_pinch}

    class Phase2WP:
        has_aux_seg = True
        has_unified_lat = True
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            t = np.linspace(2.0, 16.0, 8)
            y = state["wp_kap"] * t * (C.CAM_FWD + 0.5 * t)
            mu = np.stack([t, y], axis=1)
            b = np.full((8, 2), 0.25, dtype=float)
            lat = dict(e=state["e"], psi=0.0, W=3.5, sd_e=state["sd"], sd_psi=0.02, sd_W=0.1)
            return dict(mu=mu, b=b, seg=state["seg"], aux_seg=state["seg"], crop_top=0.45, lat=lat, ms=4.0, cmd=cmd)

    # --- 1. HardRainNight stop3 departure curb escape ---
    ctl1 = Controller(cruise=8.0)
    ctl1._wp = Phase2WP()
    ctl1._wp_k, ctl1._wp_last, ctl1._wp_tstop = 0, None, 0.0
    ctl1.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "L"}]}]})
    ctl1.odo = 238.0
    ctl1._wp_yel_odo = 236.0       # recent yellow line before stop3
    ctl1._wp_yel_near_odo = 236.0  # previously triggered hold_yel_l -> pinned st=0.0, then hold_jx_l -> pinned +0.03!
    state.update(wp_kap=math.tan(0.24) / C.WHEELBASE, e=-0.95, sd=0.25, seg=aux_pinch)
    for _ in range(10):
        st1, _ = ctl1.step(night, v=2.8, dt=C.DT)
    assert st1 >= 0.16, f"curb escape steering was pinned/damped: st1={st1}"

    # --- 2. HardRainNoon 90-deg right-turn apex NEVER flattened to 0.000 ---
    ctl2 = Controller(cruise=8.0)
    ctl2._wp = Phase2WP()
    ctl2._wp_k, ctl2._wp_last, ctl2._wp_tstop = 0, None, 0.0
    ctl2.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "R"}]}]})
    ctl2.wp_nav._in_jx = True
    ctl2.steer_prev = -0.37
    state.update(wp_kap=math.tan(-0.37) / C.WHEELBASE, e=2.2, sd=0.08, seg=aux_apex)
    for _ in range(8):
        st2, _ = ctl2.step(night, v=4.3, dt=C.DT)
        assert st2 <= -0.22, f"active 90-deg right turn flattened mid-apex: st2={st2}"

    # --- 3. MidRainyNight tl_id=16 red-light approach caps pre-stop left steering <= 0.08 ---
    ctl3 = Controller(cruise=8.0)
    ctl3._wp = Phase2WP()
    ctl3._wp_k, ctl3._wp_last, ctl3._wp_tstop = 0, None, 0.0
    ctl3.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "L"}]}]})
    driv_wide = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_wide, y_left=4.5, y_right=-7.5, x_near=4.5, x_far=25.0)
    aux_wide = _make_aux_seg_from_full(driv_wide, np.zeros_like(driv_wide), np.zeros_like(driv_wide))
    state.update(wp_kap=math.tan(0.30) / C.WHEELBASE, e=0.0, sd=0.06, seg=aux_wide)
    ctl3.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=3.0, meas=True, go=False, box=None)
    for _ in range(6):
        st3_red, _ = ctl3.step(night, v=2.0, dt=C.DT)
    assert st3_red <= 0.085, f"pre-cranked left steer before red stop line: st3_red={st3_red}"

    # Light turns GREEN -> full left turn executes cleanly!
    ctl3.tl.update(col="green", d=None)
    for _ in range(10):
        st3_grn, _ = ctl3.step(night, v=3.5, dt=C.DT)
    assert st3_grn >= 0.22, f"left turn blocked after green release: st3_grn={st3_grn}"


def test_overhead_veh_tl_pinhole_depth_close_red_no_throttle_and_past_line_clear(monkeypatch):
    """Replays Phase 2 r2 tl_id=16 overshoot (+5m overestimate) & s=374.2m past-line false TL brake:
    1. Overhead 3-lamp VEH_TL at true Z=30.0m (z=5.15m, H=1.19m -> yc=157.1px, h=12.7px) estimates Z ~ 30.0m
       (not 35m!) when light_cls=True, stopping 4-5m BEFORE the stop line instead of 1m past it.
    2. Approaching a close active RED light (d=6.5m, v=2.0m/s) NEVER re-accelerates (accel <= 0.0).
    3. Moving past a genuinely measured stop line at speed (st['d']=-0.41m, v=4.0m/s) clears cleanly."""
    from road_vision.perception import light_cls
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        mc=False,
    )
    img = _make_day_road_img()
    # Exact projection of overhead VEH_TL (z=5.15m, H=1.19m) at Z_true = 30.0 m:
    # yc = 180 - 320*(5.15-3.0)/30.0 = 157.07 px, h = 320*1.19/30.0 = 12.69 px -> y=151, h=13
    veh_box_30m = (316, 151, 5, 13)
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [
        (dl_detector.TRAFFIC_LIGHT, 0.90, veh_box_30m),
    ])
    monkeypatch.setattr(light_cls, "color", lambda im, box: ("red", 0.98))
    dl_detector._last_tl_boxes.clear()
    boxes = dl_detector.tl_boxes(img, C.CY)
    assert len(boxes) == 1
    assert 28.5 <= boxes[0]["Z"] <= 31.0, f"overhead VEH_TL Z bias not fixed: Z={boxes[0]['Z']}"

    # 2. Close active RED (d=6.5m, v=2.0m/s, v_tl ~ 4.0 > v + 1.4): MUST coast (accel <= 0.0), zero throttle tap!
    ctl = Controller(cruise=8.33)
    ctl.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=6.5, meas=True, go=False, box=None)
    monkeypatch.setattr(dl_detector, "detect_all", lambda im, cen, yh, fs: ([], [], []))
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda im, y_h=C.CY, already_active=False: dict(color="red", box=veh_box_30m, Z=34.5, score=0.90, p_cls=0.98),
    )
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda im, y_h=C.CY: None)
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (295, 6.5))
    _, acc_red = ctl.step(img, v=2.0, dt=C.DT)
    assert acc_red <= 0.0, f"re-accelerated toward close red stop line: acc={acc_red}"

    # 3. Past genuinely measured stop line at speed (st['d']=-0.41m, v=4.0m/s) -> clears cleanly (no false brake!)
    ctl2 = Controller(cruise=8.33)
    ctl2.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=-0.41, meas=True, go=False, box=None)
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: None)
    v_tl2, a_tl2 = ctl2._tl_logic(img, v=4.0, dt=C.DT, center=None, y_h=C.CY)
    assert v_tl2 is None and a_tl2 is None and ctl2.tl["col"] is None


def test_green_launch_lturn_pullout_and_fast_green_release(monkeypatch):
    """Replays Phase 2 r3 micro-fixes:
    1. After a full RED stop (v < 0.35) with wp_cmd == 'L', green launch caps left steer <= 0.08 rad for
       the first 4.5 m of launch odometry (pulling straight into the intersection box before turning left),
       then releases cleanly to full left turn >= 0.22 rad!
    2. Crisp green-light release: high-conf green while moving (v > 0.8) releases on tick 1 (<=0.05s),
       and standstill green releases within 2 ticks (<=0.10s), eliminating 0.75s green-release tails."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        wp_head="active",
        wp_head_every=1,
        mc=False,
        peds=False,
    )
    night = _make_night_road_img()
    driv_wide = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_wide, y_left=4.5, y_right=-7.5, x_near=4.5, x_far=25.0)
    aux_wide = _make_aux_seg_from_full(driv_wide, np.zeros_like(driv_wide), np.zeros_like(driv_wide))

    class LeftWP:
        has_aux_seg = True
        has_unified_lat = False
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            t = np.linspace(2.0, 16.0, 8)
            y = (math.tan(0.30) / C.WHEELBASE) * t * (C.CAM_FWD + 0.5 * t)
            return dict(mu=np.stack([t, y], axis=1), b=np.full((8, 2), 0.20),
                        seg=aux_wide, aux_seg=aux_wide, crop_top=0.45, lat=None, ms=3.0, cmd=cmd)

    tl_live = {"col": "red", "sc": 0.90, "p": 0.98}
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(dl_detector, "detect_all", lambda im, cen, yh, fs: ([], [], []))
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda im, y_h=C.CY: None)
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda im, y_h=C.CY, already_active=False: dict(
            color=tl_live["col"], box=(310, 130, 10, 26), Z=30.0, score=tl_live["sc"], p_cls=tl_live["p"]
        ),
    )
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (295, 2.0))

    # 1. Full RED stop at odo=1293.7m with cmd=='L', then GREEN launch: holds <= 0.085 for first 4.5m, then full L!
    ctl = Controller(cruise=8.33)
    ctl._wp = LeftWP()
    ctl._wp_k, ctl._wp_last, ctl._wp_tstop = 0, None, 0.0
    ctl.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "L"}]}]})
    ctl.odo = 1293.7
    ctl.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=2.0, meas=True, go=False, box=None)
    for _ in range(10):  # 0.5s full stop on red -> held >= 0.4s, _tl_red_l_launch_odo = 1293.7
        ctl.step(night, v=0.0, dt=C.DT)
    assert ctl._tl_red_l_launch_odo == pytest.approx(1293.7, abs=0.05)

    # Light turns GREEN -> releases within 2 ticks at standstill!
    tl_live["col"] = "green"
    ctl.step(night, v=0.0, dt=C.DT)
    ctl.step(night, v=0.0, dt=C.DT)
    assert ctl.tl["col"] == "green"

    # Pull out 3.0m (v=3.0m/s * 20 ticks = 3.0m < 4.5m): MUST keep left steer <= 0.085 rad!
    for _ in range(20):
        st_pull, _ = ctl.step(night, v=3.0, dt=C.DT)
        assert st_pull <= 0.085, f"early left cut during pull-out: odo={ctl.odo:.2f}, st={st_pull}"

    # Continue past 4.5m (another 25 ticks -> +3.75m -> total 6.75m > 4.5m): full left turn engages cleanly!
    for _ in range(25):
        st_turn, _ = ctl.step(night, v=3.0, dt=C.DT)
    assert st_turn >= 0.22, f"left turn failed to engage after 4.5m pull-out: st={st_turn}"

    # 2. Moving approach (v=4.0m/s) when active RED turns high-conf GREEN -> releases on the VERY FIRST TICK!
    ctl2 = Controller(cruise=8.33)
    ctl2.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=12.0, meas=True, go=False, box=None)
    tl_live.update(col="green", sc=0.82, p=0.96)
    v_tl_go, a_tl_go = ctl2._tl_logic(night, v=4.0, dt=C.DT, center=None, y_h=C.CY)
    assert ctl2.tl["col"] == "green" and v_tl_go is None and a_tl_go is None


def test_midturn_cross_street_tl_and_unmeasured_past_line_ignored(monkeypatch):
    """Replays MidRainyNight part1 4 mid-turn negative-d false TL jabs (s=374.6, 602.7, 1150.8, 1543.4m):
    1. Fresh cross-street RED seen mid-turn (|steer|>=0.14, d<3.0, v>2.0) or at d<=1.2 while v>2.4 MUST NOT brake!
    2. Dead-reckoned unmeasured st['d'] <= 0.10 while moving v > 2.4 clears cleanly without mid-junction jab.
    3. Real straight red-light approach (d=14m, steer=0.0, v=6.0) still arms & stops normally."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        mc=False,
    )
    night = _make_night_road_img()
    live = {"Z": 26.0}
    monkeypatch.setattr(dl_detector, "yolo_raw_cached", lambda im: [])
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda im, y_h=C.CY: None)
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda im, y_h=C.CY, already_active=False: dict(
            color="red", box=(310, 140, 10, 26), Z=live["Z"], score=0.90, p_cls=0.98
        ),
    )
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: None)

    # 1a. Mid-90-deg left turn (steer=+0.27, v=4.1 m/s) catches cross-street RED at Z=29.5m (d=1.5m < 3.0m) -> ignored!
    live["Z"] = 29.5
    ctl1 = Controller(cruise=8.33)
    ctl1.steer_prev = 0.27
    ctl1.tl = dict(hist=deque(["red", "red"], maxlen=10), lost=0, col=None, d=None, meas=False, go=False, box=None)
    v_tl, a_tl = ctl1._tl_logic(night, v=4.1, dt=C.DT, center=None, y_h=C.CY)
    assert v_tl is None and a_tl is None and ctl1.tl["col"] is None

    # 1b. Straight moving bus (v=3.8 m/s) catches fresh close RED at Z=26.0m (d=0.0 <= 1.2m) -> ignored!
    live["Z"] = 26.0
    ctl2 = Controller(cruise=8.33)
    ctl2.steer_prev = 0.02
    ctl2.tl = dict(hist=deque(["red", "red"], maxlen=10), lost=0, col=None, d=None, meas=False, go=False, box=None)
    v_tl2, a_tl2 = ctl2._tl_logic(night, v=3.8, dt=C.DT, center=None, y_h=C.CY)
    assert v_tl2 is None and a_tl2 is None and ctl2.tl["col"] is None

    # 2. Unmeasured dead-reckoned st['d']=-0.15m (meas=False!) while moving v=4.0 m/s -> clears cleanly!
    ctl3 = Controller(cruise=8.33)
    ctl3.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=-0.15, meas=False, go=False, box=None)
    v_tl3, a_tl3 = ctl3._tl_logic(night, v=4.0, dt=C.DT, center=None, y_h=C.CY)
    assert v_tl3 is None and a_tl3 is None and ctl3.tl["col"] is None

    # 3. Real straight red-light approach (Z=42m -> d=14m, steer=0.0, v=6.0) -> MUST lock and command stop!
    live["Z"] = 42.0
    ctl4 = Controller(cruise=8.33)
    ctl4.steer_prev = 0.0
    ctl4.tl = dict(hist=deque(["red", "red"], maxlen=10), lost=0, col=None, d=None, meas=False, go=False, box=None)
    v_tl4, _ = ctl4._tl_logic(night, v=6.0, dt=C.DT, center=None, y_h=C.CY)
    assert ctl4.tl["col"] == "red" and v_tl4 is not None


def test_clearnoon_tight_lturn_no_false_yel_wide_and_clearnight_rturn_no_left_drift():
    """Replays Batch A ClearNoon (s=270..292m) and ClearNight (s=1718..1741m) off-route root causes:
    1. Docking right on a 2-lane road (y8=2.95m, d10=1.2m) MUST NOT set _wp_yel_wide_odo, so the subsequent
       tight 2-lane T-junction left turn (d10=3.9m) does NOT delay 14.5m or cap steer at +0.29 (reaches >= +0.34!).
    2. Inside a right-turn junction (wp_cmd=='R', in_jx=True) with wide open right asphalt (d10=5.5m >= 2.5m),
       leftward drift/branch-flip (+0.15..+0.29 rad) is strictly capped <= 0.035 rad while normal right steer passes!"""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        wp_head="active",
        wp_head_every=1,
        wp_yellow_guard=True,
        fsd_smooth=True,
        adaptive_safety=True,
        tlight=False,
        peds=False,
        mc=False,
    )
    day = _make_day_road_img()
    night = _make_night_road_img()

    # 1. 2-lane stop3 dock with yellow centerline at y8 = 2.95m (due to curb offset) and d10 = 1.2m
    driv_curb = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_curb, y_left=3.5, y_right=-1.2)
    yel_dock = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(yel_dock, y_left=3.10, y_right=2.80)
    aux_dock = _make_aux_seg_from_full(driv_curb, np.zeros_like(driv_curb), yel_dock)

    # Tight 2-lane T-junction (d10 = 3.9m, no lane lines -> nh_on=1)
    driv_tj = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_tj, y_left=4.0, y_right=-3.9)
    aux_tj = _make_aux_seg_from_full(driv_tj, np.zeros_like(driv_tj), np.zeros_like(driv_tj))

    # Wide right-turn T-junction (d10 = 6.5m)
    driv_wide = np.zeros((C.IMG_H, C.IMG_W), dtype=np.uint8)
    _draw_ground_band(driv_wide, y_left=4.0, y_right=-6.5)
    aux_wide = _make_aux_seg_from_full(driv_wide, np.zeros_like(driv_wide), np.zeros_like(driv_wide))

    state = {"wp_kap": 0.0, "seg": aux_dock}

    class BatchAWP:
        has_aux_seg = True
        has_unified_lat = False
        spec = dict(lathead.SPEC_DEFAULT)

        def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
            t = np.linspace(2.0, 16.0, 8)
            y = state["wp_kap"] * t * (C.CAM_FWD + 0.5 * t)
            return dict(mu=np.stack([t, y], axis=1), b=np.full((8, 2), 0.16),
                        seg=state["seg"], aux_seg=state["seg"], crop_top=0.45, lat=None, ms=3.0, cmd=cmd)

    # 1. ClearNoon stop3 dock -> MUST NOT set _wp_yel_wide_odo, and tight T-junction left turn MUST exceed +0.34!
    ctl1 = Controller(cruise=8.33)
    ctl1._wp = BatchAWP()
    ctl1._wp_k, ctl1._wp_last, ctl1._wp_tstop = 0, None, 0.0
    ctl1.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "L"}]}]})
    ctl1.odo = 240.0
    for _ in range(4):
        ctl1.step(day, v=3.0, dt=C.DT)
    assert getattr(ctl1, "_wp_yel_wide_odo", -1e9) < 0.0  # NOT falsely flagged as 4-lane boulevard!

    state.update(wp_kap=math.tan(0.45) / C.WHEELBASE, seg=aux_tj)
    ctl1.odo = 285.0
    ctl1._wp_jx_odo0 = 269.5
    for _ in range(12):
        st_l, _ = ctl1.step(day, v=4.0, dt=C.DT)
    assert st_l >= 0.34, f"tight 2-lane left turn was wrongly capped at 0.29: st_l={st_l}"

    # 2. ClearNight T-junction with wp_cmd=='R' & wide right asphalt (d10=6.5m): leftward drift capped <= 0.035!
    ctl2 = Controller(cruise=8.33)
    ctl2._wp = BatchAWP()
    ctl2._wp_k, ctl2._wp_last, ctl2._wp_tstop = 0, None, 0.0
    ctl2.wp_nav = WPCommandQueue({"legs": [{"junctions": [{"cmd": "R"}]}]})
    ctl2.odo = 1718.0
    ctl2.wp_nav._in_jx = True
    state.update(wp_kap=math.tan(0.25) / C.WHEELBASE, seg=aux_wide)
    for _ in range(10):
        st_r_drift, _ = ctl2.step(night, v=3.5, dt=C.DT)
        assert st_r_drift <= 0.035, f"right-turn junction drifted left: st={st_r_drift}"

    # Genuine right steering inside the same junction executes freely!
    state.update(wp_kap=math.tan(-0.40) / C.WHEELBASE, seg=aux_wide)
    for _ in range(10):
        st_r_ok, _ = ctl2.step(night, v=3.8, dt=C.DT)
    assert st_r_ok <= -0.30


def test_red_light_smooth_approach_no_early_stop_and_stopline_rtor(monkeypatch):
    """Red-light stop-line approach & 2026 strict RTOR:
    1. Far red light (d=16.0m, v=2.0m/s) MUST NOT kill throttle to 0.0 (no early stop 15m before stop line).
    2. Slow crawl 6m before red stop line (st['d']=6.5m, v=0.20m/s) MUST NOT lock standstill or start RTOR early.
    3. Once stopped right behind stop line (st['d']=2.0m, v=0.0m/s), locks cleanly and executes strict 2026 RTOR."""
    C.OPTS.clear()
    C.OPTS.update(
        C.OPTS_DEFAULT,
        det_backend="yolo11n",
        light_cls=True,
        fsd_smooth=True,
        tl_fovea=False,
        tl_noev_s=2.5,
        tl_hold_max_s=55.0,
        ped_tl=True,
        rtor_kr=True,
        mc=False,
    )
    img, veh_box = _make_tl_patch("day_red")
    monkeypatch.setattr(dl_detector, "detect_all", lambda im, cen, yh, fs: ([], [], []))
    monkeypatch.setattr(dl_detector, "viz_all", lambda im, cen, yh: [])
    monkeypatch.setattr(
        dl_detector, "detect_tl_yolo",
        lambda im, y_h=C.CY, already_active=False: dict(color="red", box=veh_box, Z=44.0, score=0.90, p_cls=0.98),
    )
    monkeypatch.setattr(dl_detector, "detect_ped_tl_yolo", lambda im, y_h=C.CY: None)

    # 1. Far red light (16m away, moving slowly at 2.0 m/s): must smoothly approach (accel > 0), NOT stop far back!
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (260, 16.0))
    ctl = Controller(cruise=8.33)
    ctl.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=16.0, meas=True, go=False, box=None)
    ctl.dbg_r25["wp_cmd"] = "R"
    _, acc_far = ctl.step(img, v=2.0, dt=C.DT)
    assert acc_far > 0.0, f"killed throttle 16m before red stop line: acc={acc_far}"

    # 2. Slow crawl 11.5m before stop line (no close crosswalk, v=0.20m/s): must NOT lock standstill or start RTOR early!
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (272, 11.5))
    ctl2 = Controller(cruise=8.33)
    ctl2.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=11.5, meas=True, go=False, box=None)
    ctl2.dbg_r25["wp_cmd"] = "R"
    v_tl_mid, _ = ctl2._tl_logic(img, 0.20, C.DT, None, C.CY)
    assert v_tl_mid is not None and v_tl_mid > 1.0, f"locked standstill 11.5m before stop line: v_tl={v_tl_mid}"
    assert ctl2.tl["rtor_pause_s"] == 0.0, f"started RTOR pause 11.5m before stop line: {ctl2.tl['rtor_pause_s']}"
    _, acc_mid = ctl2.step(img, v=0.20, dt=C.DT)
    assert acc_mid > 0.0, f"failed to creep up to stop line from 11.5m: acc={acc_mid}"

    # 2b. Regression for s=356.5m overshoot: close red/crosswalk (cw_d=5.89m or tl_d=9.0m, v=1.27m/s) MUST NOT pulse throttle!
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (280, 9.0))
    ctl_cw = Controller(cruise=8.33)
    ctl_cw.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=9.0, meas=True, go=False, box=None)
    ctl_cw.cw_d = 5.89
    ctl_cw.dbg_r25["wp_cmd"] = "L"
    _, acc_cw = ctl_cw.step(img, v=1.27, dt=C.DT)
    assert acc_cw <= 0.0, f"pulsed positive throttle inside close red/crosswalk zone: acc={acc_cw}"

    # 3. Stopped right behind stop line (st['d']=2.0m, d_rem=1.0m, v=0.0m/s): locks cleanly & executes 3.05s RTOR!
    monkeypatch.setattr(P, "detect_stop_line", lambda im, lc, yh: (295, 2.0))
    ctl3 = Controller(cruise=8.33)
    ctl3.tl = dict(hist=deque(["red"] * 5, maxlen=10), lost=0, col="red", d=2.0, meas=True, go=False, box=None)
    ctl3.dbg_r25["wp_cmd"] = "R"
    for _ in range(60):
        v_tl_s, a_tl_s = ctl3._tl_logic(img, 0.0, C.DT, None, C.CY)
        assert v_tl_s == 0.0 and a_tl_s == -1.50 and ctl3.tl["rtor_state"] == "PAUSE_3S"
    v_go, a_go = ctl3._tl_logic(img, 0.0, C.DT, None, C.CY)
    assert v_go is None and a_go is None and ctl3.tl["rtor_state"] == "GO_AFTER_3S"
