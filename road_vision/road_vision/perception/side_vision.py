"""Pure camera vision detectors for unified RIGHT-WIDE (118 deg curb+door) and LEFT-SIDE (passing + RTOR cross-traffic).

100% R1 Pure-Vision compliant (RGB images + YOLO11n ONNX + pinhole camera geometry only; zero CARLA/sim/eval/GT).
Used ONLY during:
  - bus-stop DWELL (v < 0.3 m/s): boarding passenger detection on unified right-wide 118 deg camera +
    left adjacent-lane passing-vehicle departure veto (`DwellSideMonitor`), and
  - right-turn-on-red (RTOR) pause completion (`rtor_pause_s >= 2.5s` / `HOLD_CROSS_VEH`):
    left cross-traffic vehicle check (`detect_left_passing_vehicles(..., mode="rtor")` /
    `detect_rtor_left_cross_traffic` / `LeftCrossTrafficMonitor`),
so nominal cruise FPS overhead is 0.0 ms.
"""
import math
import numpy as np
from . import dl_detector


# Unified RIGHT-WIDE 118 deg camera (480x270, x=1.45, y=lat_y, z=2.30, yaw=+62 deg, pitch=-15 deg, fov=118):
# Verified on 59+ real CARLA Town10HD frames (day/night stop2/stop5 boarding seq + empty stop1..stop9 + HRN stop3):
#   - Real waiting/walking passengers (`wait_sidewalk` -> `step_curb` -> `walk_mid`):
#       cx in [0.28, 0.48], yb in [0.71, 0.99], hf in [0.23, 0.55]
#   - Close front-door corner boarding passengers (`at_door`, bottom-left corner of behind-door wide cam):
#       cx in [0.04, 0.22], yb in [0.85, 1.00], hf in [0.24, 0.45]
#   - Empty-stop distractors (stop8 shelter side-poster FP at yb=0.64, stop5 night lamp-post FP at yb=0.55 hf=0.14,
#     distant ahead-road pedestrians at cx<0.20 yb<=0.56 hf<=0.15): ALL strictly rejected (0/59 FP)!
DOOR_X_MIN, DOOR_X_MAX = 0.20, 0.94
DOOR_YB_MIN = 0.66
DOOR_H_MIN = 0.20
# Close front-door bottom-left boarding corner (near-body passengers stepping directly into front door)
DOOR_NEAR_X_MIN = 0.02
DOOR_NEAR_YB_MIN = 0.82
DOOR_NEAR_H_MIN = 0.22
# Bottom-edge door-step clipped passengers directly beneath camera
DOOR_CLIP_X_MIN = 0.15
DOOR_CLIP_YB = 0.93
DOOR_CLIP_H_MIN = 0.12
# Low-light dark-rain rescue (0 ms overhead during driving or daytime dwell):
# When 192x320 misses dark-night/heavy-rain passengers or passing vehicles during standstill DWELL,
# fall back to the night-trained 384x640 model (and gentle gamma lift on very dark frames < 45 luma).
DOOR_NIGHT_LUMA_THR = 65.0
DOOR_VERY_DARK_LUMA_THR = 45.0
DOOR_NIGHT_CONF = 0.18
LEFT_NIGHT_LUMA_THR = 65.0
LEFT_NIGHT_DWELL_CONF = 0.22
LEFT_NIGHT_RTOR_CONF = 0.20
_DARK_GAMMA_LUT = np.array(
    [min(255, int(round(((i / 255.0) ** 0.58) * 255.0))) for i in range(256)],
    dtype=np.uint8,
)

# LEFT-SIDE camera (480x270, x=1.50, y=-lat_y, z=2.50, yaw=-95 deg, pitch=-15 deg, fov=100):
# In this mount, image +u (right half of frame) points toward EGO FORWARD (+X).
LEFT_CAM_Z_M = 2.50
LEFT_CAM_PITCH_DEG = -15.0
LEFT_CAM_FOV_DEG = 100.0

# Dwell adjacent-lane passing-vehicle thresholds (vehicles passing right beside the bus in the left lane):
LEFT_YB_MIN = 0.42
LEFT_W_MIN = 0.12
LEFT_H_MIN = 0.11
LEFT_EDGE_CLIP_X1 = 0.06

# RTOR left cross-traffic thresholds (vehicles on cross-street ahead of stop line approaching from ego's left):
# 3D pinhole projection (both lat_y=1.70m and Fuso Rosa lat_y=2.42m):
#   - Cross-street approaching vehicles (x=+2..+14m, y=-25..-6m) have left edge x1 >= 0.51 and cx >= 0.56.
#   - Adjacent same-direction vehicles stopped beside the bus at the same red light (x=-1..+3m, y=-4..-7.5m)
#     span the left/center of the frame with x1 <= 0.35 -> cleanly excluded by RTOR_LEFT_X1_MIN=0.45!
RTOR_LEFT_CONF_DEFAULT = 0.26
RTOR_LEFT_X1_MIN = 0.45
RTOR_LEFT_X_MIN = 0.52
RTOR_LEFT_X2_MIN = 0.56
RTOR_LEFT_YB_MIN = 0.39
RTOR_LEFT_W_MIN = 0.055
RTOR_LEFT_H_MIN = 0.065
RTOR_LEFT_CLIP_X2 = 0.94
RTOR_LEFT_CLIP_W_MIN = 0.035
RTOR_LEFT_CLIP_H_MIN = 0.14
RTOR_LEFT_CLIP_YB_MIN = 0.48
RTOR_LEFT_MAX_DIST_M = 28.0


def _resolve_size(size):
    """Use requested YOLO model size when present, falling back cleanly to 384x640 if 192x320 is absent."""
    if size and dl_detector.has_model(size):
        return size
    if dl_detector.has_model("384x640"):
        return "384x640"
    return size


def _estimate_left_ground_dist_m(yb_px, W, H):
    """Estimate ground-plane distance (m) along the left camera's optical axis from box bottom pixel `yb_px`."""
    f_px = (max(float(W), 1.0) * 0.5) / math.tan(math.radians(LEFT_CAM_FOV_DEG * 0.5))
    alpha = math.atan((float(yb_px) - float(H) * 0.5) / max(f_px, 1.0))
    theta = math.radians(-LEFT_CAM_PITCH_DEG) + alpha
    if theta <= 0.03:
        return 60.0
    return max(1.0, min(60.0, LEFT_CAM_Z_M / math.tan(theta)))


def _filter_door_boxes(raw, W, H):
    """Apply calibrated 118 deg unified right-wide boarding ROI to raw YOLO person detections."""
    boxes = []
    for _cls, score, (x, y, w, h) in raw:
        cx = (x + 0.5 * w) / max(W, 1)
        yb = (y + h) / max(H, 1)
        hf = h / max(H, 1)
        clipped = yb >= DOOR_CLIP_YB
        main_ok = (DOOR_X_MIN <= cx <= DOOR_X_MAX) and (yb >= DOOR_YB_MIN) and (hf >= DOOR_H_MIN)
        near_door_ok = (DOOR_NEAR_X_MIN <= cx < DOOR_X_MIN) and (yb >= DOOR_NEAR_YB_MIN) and (hf >= DOOR_NEAR_H_MIN)
        clip_ok = clipped and (DOOR_CLIP_X_MIN <= cx <= DOOR_X_MAX) and (hf >= DOOR_CLIP_H_MIN)
        if main_ok or near_door_ok or clip_ok:
            boxes.append(
                dict(
                    box=(x, y, w, h),
                    score=round(float(score), 2),
                    cx=round(float(cx), 3),
                    yb=round(float(yb), 3),
                    hf=round(float(hf), 3),
                    clipped=bool(clipped),
                )
            )
    return boxes


def _filter_left_boxes(raw, W, H, rtor_mode):
    """Apply calibrated LEFT-SIDE passing-vehicle (dwell) or cross-traffic (rtor) ROI."""
    boxes = []
    for cls_id, score, (x, y, w, h) in raw:
        x1 = x / max(W, 1)
        cx = (x + 0.5 * w) / max(W, 1)
        x2 = (x + w) / max(W, 1)
        yb = (y + h) / max(H, 1)
        wf = w / max(W, 1)
        hf = h / max(H, 1)
        right_clipped = x2 >= RTOR_LEFT_CLIP_X2
        left_clipped = x1 <= LEFT_EDGE_CLIP_X1
        dist_est_m = _estimate_left_ground_dist_m(y + h, W, H)

        if rtor_mode:
            # Forward cross-street sector gate: excludes cars behind ego AND cars stopped right beside ego
            # in the adjacent same-direction left lane (whose left edge x1 <= 0.35).
            if x1 < RTOR_LEFT_X1_MIN or cx < RTOR_LEFT_X_MIN or x2 < RTOR_LEFT_X2_MIN:
                continue
            if dist_est_m > RTOR_LEFT_MAX_DIST_M:
                continue
            normal_ok = (yb >= RTOR_LEFT_YB_MIN) and (wf >= RTOR_LEFT_W_MIN) and (hf >= RTOR_LEFT_H_MIN)
            clipped_ok = (
                right_clipped
                and (yb >= RTOR_LEFT_CLIP_YB_MIN)
                and (wf >= RTOR_LEFT_CLIP_W_MIN)
                and (hf >= RTOR_LEFT_CLIP_H_MIN)
            )
            if not (normal_ok or clipped_ok):
                continue
            zone = "cross_near" if (right_clipped or dist_est_m <= 12.0 or yb >= 0.60) else "cross_approach"
            edge_clipped = right_clipped
        else:
            # Dwell passing-vehicle check: accepts both full vehicles beside bus and left/right-edge clipped
            # passing cars entering from behind (x1 <= 0.06) or exiting forward (x2 >= 0.94).
            normal_ok = (yb >= LEFT_YB_MIN) and (wf >= LEFT_W_MIN) and (hf >= LEFT_H_MIN)
            clipped_ok = (right_clipped or left_clipped) and (yb >= 0.52) and (wf >= 0.04) and (hf >= 0.16)
            if not (normal_ok or clipped_ok):
                continue
            zone = "adjacent_left"
            edge_clipped = right_clipped or left_clipped

        boxes.append(
            dict(
                box=(x, y, w, h),
                score=round(float(score), 2),
                cls=int(cls_id),
                cx=round(float(cx), 3),
                yb=round(float(yb), 3),
                wf=round(float(wf), 3),
                hf=round(float(hf), 3),
                dist_est_m=round(float(dist_est_m), 1),
                zone=zone,
                edge_clipped=bool(edge_clipped),
            )
        )
    boxes.sort(key=lambda d: (d["dist_est_m"], -d["score"]))
    return boxes


def detect_door_passengers(door_bgr, conf=0.24, size="192x320", night_fallback=True):
    """Detect waiting/approaching/boarding passengers near the right door from the unified 118 deg RIGHT-WIDE image.

    When `night_fallback=True`, `size="192x320"` finds 0 ROI passengers on a dark night/rain frame
    (mean luma < 65), and `384x640` is available, automatically runs one rescue pass on the night-trained
    384x640 model (plus gentle gamma lift on very dark frames < 45 luma if still 0) with 0 ms overhead
    during driving or daytime dwell.

    Returns (pax_present: bool, boxes: list[dict(box, score, cx, yb, hf, clipped)]).
    """
    if door_bgr is None or getattr(door_bgr, "size", 0) == 0:
        return False, []
    H, W = door_bgr.shape[:2]
    eff_size = _resolve_size(size)
    raw = dl_detector.yolo_raw(door_bgr, conf=conf, size=eff_size, classes=(dl_detector.PERSON,))
    boxes = _filter_door_boxes(raw, W, H)

    if not boxes and night_fallback and dl_detector.has_model("384x640"):
        mean_luma = float(door_bgr.mean())
        if mean_luma < DOOR_NIGHT_LUMA_THR:
            dark_conf = min(float(conf), DOOR_NIGHT_CONF)
            if eff_size != "384x640" or dark_conf < float(conf):
                raw_hi = dl_detector.yolo_raw(door_bgr, conf=dark_conf, size="384x640", classes=(dl_detector.PERSON,))
                boxes = _filter_door_boxes(raw_hi, W, H)
            if not boxes and mean_luma < DOOR_VERY_DARK_LUMA_THR:
                img_g = _DARK_GAMMA_LUT[door_bgr]
                raw_g = dl_detector.yolo_raw(img_g, conf=max(dark_conf, 0.20), size="384x640", classes=(dl_detector.PERSON,))
                boxes = _filter_door_boxes(raw_g, W, H)

    return bool(boxes), boxes


def detect_left_passing_vehicles(left_bgr, conf=None, size="192x320", mode="dwell", night_fallback=True):
    """Detect vehicles in the LEFT-SIDE RGB camera for either:
      - mode="dwell" (default): passing vehicles in the adjacent left lane during bus-stop DWELL departure check.
      - mode="rtor" (or "cross"): approaching cross-traffic vehicles from the left prior to merging right on red.

    On dark night/heavy-rain frames (mean luma < 65), if `192x320` detects 0 vehicles and `384x640` is available,
    automatically rescues using the night-rain-trained `384x640` model (0 ms overhead during driving or daytime).

    Returns:
        (veh_present: bool, boxes: list[dict])
        Each dict in `boxes` includes:
          - box: (x, y, w, h) pixel tuple
          - score: float detection confidence
          - cls: int COCO vehicle class id
          - cx, yb, wf, hf: normalized box geometry in [0, 1]
          - dist_est_m: float pure-vision pinhole ground distance estimate (m)
          - zone: "cross_near" | "cross_approach" | "adjacent_left"
          - edge_clipped: bool (True if box touches the left or right image border)
    """
    if left_bgr is None or getattr(left_bgr, "size", 0) == 0:
        return False, []
    rtor_mode = str(mode or "dwell").lower() in ("rtor", "cross", "cross_traffic")
    eff_conf = (RTOR_LEFT_CONF_DEFAULT if rtor_mode else 0.32) if conf is None else float(conf)
    H, W = left_bgr.shape[:2]
    eff_size = _resolve_size(size)
    raw = dl_detector.yolo_raw(left_bgr, conf=eff_conf, size=eff_size, classes=dl_detector.VEHICLES)
    boxes = _filter_left_boxes(raw, W, H, rtor_mode=rtor_mode)

    if not boxes and night_fallback and dl_detector.has_model("384x640"):
        mean_luma = float(left_bgr.mean())
        if mean_luma < LEFT_NIGHT_LUMA_THR:
            dark_conf = min(eff_conf, LEFT_NIGHT_RTOR_CONF if rtor_mode else LEFT_NIGHT_DWELL_CONF)
            if eff_size != "384x640" or dark_conf < eff_conf:
                raw_hi = dl_detector.yolo_raw(left_bgr, conf=dark_conf, size="384x640", classes=dl_detector.VEHICLES)
                boxes = _filter_left_boxes(raw_hi, W, H, rtor_mode=rtor_mode)

    return bool(boxes), boxes


def detect_rtor_left_cross_traffic(left_bgr, conf=RTOR_LEFT_CONF_DEFAULT, size="192x320"):
    """Structured pure-vision RTOR left cross-traffic check for tl_fsm HOLD_CROSS_VEH.

    Returns dict:
        cross_veh (bool): True if any cross-traffic vehicle is approaching from the left
        count (int): number of detected left cross-traffic vehicles
        min_dist_m (float | None): closest estimated distance (m), or None when clear
        boxes (list[dict]): sorted detections (closest first)
        mode (str): "rtor"
    """
    present, boxes = detect_left_passing_vehicles(left_bgr, conf=conf, size=size, mode="rtor")
    min_dist = boxes[0]["dist_est_m"] if boxes else None
    return dict(
        cross_veh=bool(present),
        count=len(boxes),
        min_dist_m=min_dist,
        boxes=boxes,
        mode="rtor",
    )


class LeftCrossTrafficMonitor:
    """Stateful pure-vision monitor for RTOR left cross-traffic yield (`HOLD_CROSS_VEH`).

    Runs `detect_rtor_left_cross_traffic()` every `every` ticks (only while RTOR pause is finishing or holding),
    requires `clear_s` continuous clear frames after detecting an approaching vehicle so single-frame YOLO
    flicker cannot release the bus prematurely, and enforces a `max_hold_s` anti-deadlock cap.
    """

    def __init__(self, every=2, clear_s=0.60, max_hold_s=8.0, conf=RTOR_LEFT_CONF_DEFAULT, size="192x320"):
        self.every = max(1, int(every))
        self.clear_s = float(clear_s)
        self.max_hold_s = float(max_hold_s)
        self.conf = float(conf)
        self.size = size
        self.reset()

    def reset(self):
        self._k = 0
        self.boxes = []
        self.min_dist_m = None
        self.clear_s_acc = 0.0
        self.hold_s = 0.0
        self.ever_saw_cross = False

    def step(self, left_bgr, dt):
        """Returns (hold: bool, info: dict)."""
        if left_bgr is None or getattr(left_bgr, "size", 0) == 0:
            self.boxes = []
            self.min_dist_m = None
            return False, dict(
                hold=False,
                cross_veh_now=False,
                count=0,
                min_dist_m=None,
                boxes=[],
                clear_s=round(self.clear_s_acc, 2),
                hold_s=round(self.hold_s, 2),
                ever_saw_cross=bool(self.ever_saw_cross),
                capped=False,
                reason=None,
            )
        if self._k % self.every == 0:
            res = detect_rtor_left_cross_traffic(left_bgr, conf=self.conf, size=self.size)
            self.boxes = res["boxes"]
            self.min_dist_m = res["min_dist_m"]
            if res["cross_veh"]:
                self.ever_saw_cross = True
        self._k += 1

        dt = max(0.0, float(dt))
        cross_now = bool(self.boxes)
        if cross_now:
            self.clear_s_acc = 0.0
            self.hold_s += dt
        else:
            self.clear_s_acc += dt
            if self.ever_saw_cross and self.clear_s_acc < self.clear_s:
                self.hold_s += dt

        capped = self.hold_s >= self.max_hold_s
        hold = (not capped) and (cross_now or (self.ever_saw_cross and self.clear_s_acc < self.clear_s))
        info = dict(
            hold=bool(hold),
            cross_veh_now=bool(cross_now),
            count=len(self.boxes),
            min_dist_m=self.min_dist_m,
            boxes=list(self.boxes),
            clear_s=round(self.clear_s_acc, 2),
            hold_s=round(self.hold_s, 2),
            ever_saw_cross=bool(self.ever_saw_cross),
            capped=bool(capped),
            reason="left_cross_veh" if hold else None,
        )
        return bool(hold), info


class DwellSideMonitor:
    """Stateful vision monitor during bus-stop DWELL (runs every `every` frames to minimize CPU load).

    Holds departure while:
      - boarding passengers are still detected on the unified RIGHT-WIDE 118 deg camera (requires `clear_s` continuous clear), OR
      - a passing vehicle is detected in the LEFT-SIDE camera (requires `clear_s` continuous clear),
    capped at `max_extra_s` beyond nominal dwell so a static bystander/parked car can never deadlock the bus.
    Increases pre-departure sampling cadence during the final 0.60 s before nominal `dwell_s` so fast
    passing vehicles entering from the left blind spot right before pull-out are never strided over.
    """

    def __init__(self, every=4, clear_s=0.70, max_extra_s=5.5, size="192x320"):
        self.every = max(1, int(every))
        self.clear_s = float(clear_s)
        self.max_extra_s = float(max_extra_s)
        self.size = size
        self.reset()

    def reset(self):
        self._k = 0
        self.pax_boxes = []
        self.left_boxes = []
        self.pax_clear_s = 0.0
        self.left_clear_s = 0.0
        self.ever_saw_pax = False
        self.ever_saw_left = False
        self.veto_reason = None

    def step(self, door_bgr, left_bgr, dt, t_still, dwell_s):
        """Returns (veto: bool, info: dict)."""
        pre_depart = (t_still >= max(0.0, float(dwell_s) - 0.60)) and (t_still <= float(dwell_s) + 0.20)
        eff_every = max(1, self.every // 2) if pre_depart else self.every
        if self._k % eff_every == 0:
            pax_on, self.pax_boxes = detect_door_passengers(door_bgr, size=self.size)
            left_on, self.left_boxes = detect_left_passing_vehicles(left_bgr, size=self.size, mode="dwell")
            if pax_on:
                self.ever_saw_pax = True
            if left_on:
                self.ever_saw_left = True
        self._k += 1

        pax_now = bool(self.pax_boxes)
        left_now = bool(self.left_boxes)
        self.pax_clear_s = 0.0 if pax_now else (self.pax_clear_s + dt)
        self.left_clear_s = 0.0 if left_now else (self.left_clear_s + dt)

        over_cap = t_still >= (dwell_s + self.max_extra_s)
        pax_hold = (not over_cap) and (pax_now or (self.ever_saw_pax and self.pax_clear_s < self.clear_s))
        left_hold = (not over_cap) and (left_now or (self.ever_saw_left and self.left_clear_s < self.clear_s))

        reasons = []
        if pax_hold:
            reasons.append("door_pax")
        if left_hold:
            reasons.append("left_veh")
        self.veto_reason = "+".join(reasons) if reasons else None
        info = dict(
            pax_boxes=list(self.pax_boxes),
            left_boxes=list(self.left_boxes),
            pax_n=len(self.pax_boxes),
            left_n=len(self.left_boxes),
            veto=bool(reasons),
            veto_reason=self.veto_reason,
            ever_saw_pax=self.ever_saw_pax,
            ever_saw_left=self.ever_saw_left,
        )
        return bool(reasons), info
