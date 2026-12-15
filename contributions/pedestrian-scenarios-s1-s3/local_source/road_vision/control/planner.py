"""Vision-only controller. Inputs: camera image, ego speed (wheel odometry), turn-by-turn commands.
Target speed = min over sources (cruise, curve, lane-lost, bus stop, crosswalk, occlusion sight distance, pedestrian);
ACC and pedestrian emergency decel can override further. The binding source is reported as brake_src."""
import math
import time
from collections import deque
import numpy as np
import cv2
from .. import config as C
from ..perception.lane import LaneDetector, LatOdoGate


FS_V = 3.0          # R25: m/s cap while freespace_guard distrusts the lane fit
FS_REC_V, FS_REC_HOLD_S = 1.5, 1.0     # R26 fs_recover: creep cap, distrust latch after the guard clears
FS_ESC_V, FS_ESC_FRAC = 1.0, 0.30      # R26 fs_recover escalation after fs_stop_cap s of guard stop
FS_LANE_N, FS_LANE_TH, FS_LANE_V = 3, 0.20, 3.0   # R27 fs_lane: fire after 3 frames < 0.20 (R15.md 16), cap 3 m/s
ANCHOR_CONF, ANCHOR_BAND = 0.9, 1.5    # R27 fs_lane anchor: last good est (LANE, conf >= 0.9); arcs within +-1.5 m
ANCHOR_MAX_S = 10.0
YEL_LEFT_MIN = -1.0                    # R28: yellow "lines" further right than this are ignored (grass)
PS_V = 5.0                             # R28b post_stop_cap speed (distance: OPTS post_stop_m)
LF_HOLD_SD, LF_HOLD_V, LF_K_PSI = 1.5, 2.5, 1.0   # R29 lat_filter: heading hold when lost (sd m, cap m/s, rad/rad)
LF30_HOLD_SD, LF30_MID_V = 2.0, 4.0                # R31 lf_r31: steer back to e below 2.0 m sd (cap 4 m/s from 1.0 m), hold above


def slew_step(applied, cmd, rate, dt):
    """R24: the steering the wheel reaches in dt when it moves toward cmd at most rate rad/s."""
    return applied + max(-rate * dt, min(rate * dt, cmd - applied))
from . import junction, lane_change
from ..perception import centerline
from ..perception.stop_marker import detect_sign, detect_stop_line
from ..perception.traffic_light import detect_tl
from ..perception.stop_box import box_occupancy, OCC_THR
from ..perception import mirror
from ..perception.distance import ground_to_pixel
from ..perception.objects import free_space, detect_vehicles, detect_peds_occluders, add_profile_fg
from ..perception import dl_detector
from ..perception.background import BackgroundProfile, fg_mask
from ..perception.tracker import Tracker, PedTracker
from ..perception.pitch_kf import PitchKF
from ..perception.upright import GroundMotion, contact_motion, vertical_structure, residual_score, VS_T
from . import pure_pursuit
from .pid import PID

NAV_TOL_REL, NAV_TOL_ABS = 0.18, 7.0   # R7 nav window: +-15 % error / (1-0.15) + 5 m rounding + 2 m odometry margin
JUMP_TOL_ABS, JUMP_TOL_REL = 2.0, 0.10   # m, R7 planner jump gate: |Z_meas - stop_d| > 2 m + 10 % of stop_d = jump
CONS_TOL = 0.6        # m, R7 3-frame consistency: spread of (odo + Z) over 3 consecutive candidates
A_STOP = 1.0          # m/s^2 bus-stop comfort decel, v = sqrt(2 a d)
A_LAT = 1.2           # m/s^2 lateral comfort
A_MAX = 5.0           # m/s^2 bus max decel, ESTIMATE
A_EMERG = 11.0        # m/s^2 emergency pedestrian decel cap (maps to ~0.88 brake in CARLA BRK_MAP)
D0 = C.BLIND_Z + 1.0  # m, ACC standstill gap = near blind distance + 1 m margin (see TECH_NOTES)
T_GAP = 1.8
K_GAP, K_V = 0.25, 0.7
V_CW, A_CW = 3.0, 1.5         # crosswalk approach speed (proposal) and decel
A_CW_FF_MAX = 2.5             # R11 (cw_ff_cap): max crosswalk feed-forward decel, m/s^2 (comfort level, ESTIMATE)
CW_SEEN_X_MIN, CW_UNSEEN_S = 8.0, 0.5   # R11 (cw_unseen_release): zebra beyond 8 m (IPM 6-30 m) unseen 0.5 s -> drop
A_OCC, D_OCC_MIN = 1.5, 2.0   # sight-distance limit v <= sqrt(2 a d) behind occluders
ST_WIN, ST_MIN, ST_SPAN, ST_SB, ST_ZREL, ST_CHI = 0.6, 8, 0.4, 0.004, 0.12, 0.3   # R8-9 ped_static: s, samples, s, rad, -, chi2/dof
YT_N, YT_MIN, YT_SPAN, YT_THR, YT_ODO = 30, 10, 1.0, 0.35, 3.0   # R8-8b ped_ytrend: samples, min samples, s, m/s, m
VP_W, VP_Z, VP_DZ, VP_MISS = 1.5, 15.0, 2.0, 10   # R8-8a lead_ped_supp: m, m, m, frames
YEL_POST_M, YEL_TOL, YEL_N, YEL_V = 60.0, 0.5, 3, 4.0   # R15 yellow_rule: m after a turn, m, frames, m/s
GREEN_MAX, SIDEWALK_M = 0.35, 0.5   # R16 ped_far_gate: box share of green (plant) pixels, m beyond the right lane line
K_BND, BND_MAX, BND_YMAX = 0.03, 0.03, 4.0   # R17 hold_right_m: 1/m^2 per m short of the margin, max curvature 1/m, right-line search |Y| m
POLE_AR = 0.2                  # R15 ped_far_gate: box width / height below this beside the corridor = pole, not ped
APPR_N, APPR_GAP = 20, 3.0     # frames (1 s), m beyond the corridor edge; R8-7c ped_appr_persist
OCC_BEYOND_LEAD = 2.0               # m, R8-2 occ_phantom_rej: an occluder farther than the lead + this is hidden behind it / its own ghost
OCC_SIDE_DZ = 4.0                   # m, R8-2: a blob next to the lead box and no nearer than lead Z - this is its side face
OCC_FAR_Z, OCC_FAR_DEC = 25.0, 0.45   # R8-4a occ_far_coast: occluder farther than this limits decel to 0.45 m/s^2 (no brake)
OCC_PAR_MIN, OCC_RES_MIN = 1.5, 0.1  # R8-2b occ_res_gate: s7 s500 road-surface blob res 0.00-0.04 at 2.2-2.5 px parallax;
                                     #   s3 van at 15-25 m res p5 0.15-0.42 (med 0.5-0.68), at < 15 m p5 >= 1.4
OCC_VS_MIN, OCC_STAND_V, OCC_VS1_MIN = 0.12, 1.0, 0.45   # R8-16 occ_vs: score, m/s
ALT_CLIP_D = 3.0   # m, R8-14 alt_clip_lead
OCC_EDGE_PX, OCC_EDGE_MISS, OCC_PASS_CAP = 4, 3, 10.0   # R8-13 occ_bear_release: px, frames, m
OCC_BR_R, OCC_BR_PAD, OCC_BR_N = (0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5), 2.0 / 320.0, 2   # R8-11 occ_bear
OCC_CONS_N, OCC_CONS_DZ, OCC_CONS_REL, OCC_FAR_MISS = 2, 2.0, 0.15, 10   # R8-10 occ_far_consist
OCC_HOLD_Z, OCC_PASS_M = 15.0, 4.5   # R5: dead-reckon occluders nearer than 15 m; release 4.5 m (car length) past rear
UNSEEN_S = 1.0                      # R6: unseen this long in plain view -> the pedestrian is not there (latch release)
YIELD_HOLD_S = 1.5                  # R5: keep yielding this long after the last conflict unless the pedestrian moves away
A_PED, D_PED_STOP = 2.5, 8.2  # pedestrian yield decel, stop gap (> blind distance so feet stay visible)
# R8-20 occ_vcap: a pedestrian may step out at the occluder's rear face the moment it enters the trusted (dead-reckoned) range
# OCC_HOLD_Z. To stop for it with the usual ped gap: v*T_R + v^2/(2 A_PED) <= OCC_HOLD_Z - D_PED_STOP (9 m) -> 5.57 m/s with
# T_R 0.5 s (3-frame confirmation 0.15 s + actuation/PID lag). Applied from OCC_VCAP_Z, for occluders whose inner edge is within
# OCC_VCAP_Y of the bus axis (lane edge 1.75 m + 1.5 m = 1 s of walking at 1.5 m/s).
OCC_VCAP_Z, OCC_VCAP_Y, OCC_VCAP_TR = 25.0, C.LANE_W / 2 + 1.5, 0.5

V_SIDE_MOVING, DY_CUTIN, T_CUTIN = 3.0, 0.35, 1.5   # R7-3: m/s own speed, m/s lateral toward the lane, s to corridor entry
M_N, M_HI, M_LO = 5, 0.35, 0.15                     # R7-3c contact-edge residual: median of 5, moving >= 0.35, parked <= 0.15
SCALE_N, V_SCALE_MOVING = 20, 4.0                 # R8-5b side_scale: 1 s of pixel widths; own speed threshold m/s
PARK_Z, PARK_N = 24.0, 10                        # R8-3 cutin_park_latch: contact motion is visible inside ~24 m (R7 3c);
                                                 #   10 parked samples there latch a side track as parked
W_TOL, CUT_N = 0.35, 3                              # m bottom-width gate for lateral samples; frames for a cut-in
CUT_COAST_Z = 10.0                                  # m, R7-3: a cut-in track lost nearer than this is coasted (rear below image)
DWELL_MIN_S, DEPART_CLEAR_S, VEH_CLEAR_S = 3.0, 1.0, 2.0   # S5 min dwell, clear time before departure (2.0 s after a car was seen)

def occ_vcap():
    """R8-20: noise-independent speed cap behind a parked occluder (see OCC_VCAP_*), m/s."""
    d, a, tr = OCC_HOLD_Z - D_PED_STOP, A_PED, OCC_VCAP_TR
    return -a * tr + math.sqrt((a * tr) ** 2 + 2 * a * d)

def _green_share(img, box):
    """R16: share of vegetation pixels (HSV hue 35-85 deg/2 in OpenCV units, saturation >= 60, value >= 40) in a box."""
    import cv2
    x, y, w, h = (int(round(c)) for c in box[:4])
    b = img[max(y, 0): y + h, max(x, 0): x + w]
    if b.size == 0:
        return 0.0
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)
    return float(m.mean())


def _vs1(img, box):
    """R8-16 H2: best single column's fraction of rows with a same-sign horizontal gradient (one vertical edge)."""
    x, y, w, h = (int(v) for v in box)
    b = img[max(y, 0): y + h, max(x, 0): x + w]
    if b.shape[0] < 5 or b.shape[1] < 3:
        return 0.0
    g = cv2.blur(b.max(axis=2).astype(np.float32), (1, 3))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[1:-1] / 4.0
    return float(np.maximum((gx > VS_T).mean(axis=0), (gx < -VS_T).mean(axis=0)).max())


def _static_test(yh, ep, now):
    """R8-8/9 ped_static: does a short window (last ST_WIN s) of yaw-corrected bearings from the dead-reckoned camera
    positions fit a pedestrian standing still in the ground frame?  Unknowns (Xp, Yp) in the current heading frame, with
    the track range as a prior on Xp (sigma ST_ZREL * Z: ground-row range is pitch-noisy, bearings are not).  Each ray
    gives the perpendicular miss distance of the point; sigma = ST_SB rad * range.  Returns (chi2, dof, n) or None."""
    w = [e for e in yh if now - e[0] <= ST_WIN + 1e-6]
    if len(w) < ST_MIN or w[-1][0] - w[0][0] < ST_SPAN:
        return None
    a = np.array(w, float)
    c0, s0 = math.cos(ep), math.sin(ep)
    cx = (a[:, 2] - a[-1, 2]) * c0 + (a[:, 3] - a[-1, 3]) * s0
    cy = -(a[:, 2] - a[-1, 2]) * s0 + (a[:, 3] - a[-1, 3]) * c0
    th = a[:, 4] - ep
    sn, cs = np.sin(th), np.cos(th)
    zp = float(np.median(a[:, 5] - (a[-1, 1] - a[:, 1])))     # range at the current pose
    sig = ST_SB * np.maximum(zp - cx, 1.0)
    A = np.vstack([np.c_[sn, -cs] / sig[:, None], [1.0 / (ST_ZREL * zp), 0.0]])
    y = np.r_[(sn * cx - cs * cy) / sig, zp / (ST_ZREL * zp)]
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    r = A @ sol - y
    return float(r @ r), len(w) - 1, len(w)


def yellow_left(yl):
    """R28: keep a detected yellow line only if it is not clearly right of the bus (y8 >= YEL_LEFT_MIN). CARLA R27 ppt
    t 73-80: dry grass right of the plaza gave y8 -1..-7 m, which disqualified every fs_lane arc (mode 2 in 5/6 runs)."""
    return None if yl is None or yl["y8"] < YEL_LEFT_MIN else yl


class S2YieldGuard:
    """S2-only perception-episode latch; independent of PedTrack lifetime and GT state."""
    CLEAR_DWELL_S = 3.0
    CLEAR_MIN_INFERENCES = 5
    MAX_INFERENCE_GAP_S = 0.5
    WATCHDOG_S = 12.0
    ENTRY_CONFIRM_N = 2
    EXIT_CONFIRM_N = 3
    REID_CONFIRM_N = 2
    # Re-ID reachability covers the recorded 0.65 s gap; longer gaps fail closed.
    REID_MAX_GAP_S = 0.75
    # This trace's highest confirmed pedestrian dY estimate is 2.98 m/s; keep headroom but cap outliers.
    REID_MAX_LATERAL_SPEED_MPS = 3.5
    REID_POSITION_TOLERANCE_M = 0.25

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.phase = "IDLE"
        self.reason = None
        self.event = None
        self.started_s = None
        self.track_key = None
        self.last_obs = None
        self.pending_key = None
        self.pending_obs = None
        self.pending_n = 0
        self.history = []
        self.entry_side = None
        self.enter_n = 0
        self.entered = False
        self.exit_n = 0
        self.clear_since_s = None
        self.clear_n = 0
        self.last_inference_s = None
        self.last_update_s = None
        self.held_range_m = None
        self.watchdog_reported = False
        self.last_fresh_inference = False
        self.last_associated_track_ids = []
        self.association_detection_indices = {}
        self.last_reid_reject_reason = None
        self.last_reid_decision = None
        self.last_reid_metrics = {}

    @staticmethod
    def _sign(y):
        return 1 if y > 0 else (-1 if y < 0 else 0)

    @staticmethod
    def _finite(value):
        try:
            value = float(value)
            return math.isfinite(value)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _detection_associated(track, detection):
        track_box, detection_box = track.get("box"), detection.get("box")
        # PedTracker assigns t.box = matched_detection["box"]. The shared object
        # reference is the retained association result; equal coordinates alone
        # can belong to different people and are not sufficient evidence.
        return track_box is not None and track_box is detection_box

    @classmethod
    def _position_close(cls, a, b):
        return (cls._finite(a.get("Y")) and cls._finite(a.get("Z"))
                and cls._finite(b.get("Y")) and cls._finite(b.get("Z"))
                and abs(float(a["Y"]) - float(b["Y"])) <= 1.0
                and abs(float(a["Z"]) - float(b["Z"])) <= max(2.0, 0.2 * max(float(a["Z"]), 0.0)))

    def matches_key(self, key):
        return self.active and key == self.track_key

    def _continuous(self, prev, obs, now_s, ego_speed):
        if prev is None or not (self._finite(obs.get("Y")) and self._finite(obs.get("Z"))):
            return False
        elapsed = max(0.0, float(now_s) - float(prev["t"]))
        expected_z = max(0.0, float(prev["Z"]) - max(0.0, float(ego_speed)) * elapsed)
        return (abs(float(obs["Y"]) - float(prev["Y"])) <= 1.0
                and abs(float(obs["Z"]) - expected_z) <= max(2.0, 0.2 * max(float(prev["Z"]), 0.0)))

    def _reid_continuous(self, prev, obs, now_s, ego_speed, max_gap_s):
        metrics = {}
        if prev is None or not all(self._finite(item.get(key)) for item in (prev, obs)
                                   for key in ("Y", "Z", "dY")):
            return False, "missing_reid_motion_state", metrics
        elapsed = float(now_s) - float(prev["t"])
        metrics["elapsed_s"] = elapsed
        if elapsed <= 0.0 or elapsed > float(max_gap_s):
            return False, "reid_gap_out_of_range", metrics
        prev_dy, obs_dy = float(prev["dY"]), float(obs["dY"])
        if max(abs(prev_dy), abs(obs_dy)) > self.REID_MAX_LATERAL_SPEED_MPS:
            return False, "reid_lateral_speed_out_of_range", metrics
        delta_y = float(obs["Y"]) - float(prev["Y"])
        max_delta = (self.REID_MAX_LATERAL_SPEED_MPS * elapsed
                     + self.REID_POSITION_TOLERANCE_M)
        min_delta = -max_delta
        metrics.update(
            delta_y_m=delta_y,
            reachable_delta_y_min_m=min_delta,
            reachable_delta_y_max_m=max_delta,
            max_lateral_speed_mps=self.REID_MAX_LATERAL_SPEED_MPS,
            position_tolerance_m=self.REID_POSITION_TOLERANCE_M,
            previous_lateral_speed_mps=prev_dy,
            candidate_lateral_speed_mps=obs_dy,
        )
        if abs(delta_y) > max_delta:
            return False, "reid_lateral_motion_inconsistent", metrics
        expected_z = max(0.0, float(prev["Z"]) - max(0.0, float(ego_speed)) * elapsed)
        z_error = abs(float(obs["Z"]) - expected_z)
        z_limit = max(2.0, 0.2 * max(float(prev["Z"]), 0.0))
        metrics.update(expected_z_m=expected_z, z_error_m=z_error, z_limit_m=z_limit)
        if z_error > z_limit:
            return False, "reid_range_motion_inconsistent", metrics
        return True, None, metrics

    def _begin(self, obs, now_s):
        self.active = True
        self.phase = "PENDING"
        self.reason = "risk_hit_pending_clearance"
        self.event = "yield_guard_activated"
        self.started_s = float(now_s)
        self.track_key = None if obs is None else obs.get("key")
        self.last_obs = None if obs is None else {"key": obs.get("key"), "Y": float(obs["Y"]),
                                                    "Z": float(obs["Z"]),
                                                    "dY": float(obs.get("dY", 0.0)), "t": float(now_s)}
        self.history = [] if self.last_obs is None else [self.last_obs.copy()]
        side = 0 if obs is None else self._sign(float(obs["Y"]))
        self.entry_side = side or None
        self.held_range_m = None if obs is None else max(0.0, float(obs["Z"]))
        self.pending_key = self.pending_obs = None
        self.pending_n = self.enter_n = self.exit_n = self.clear_n = 0
        self.entered = False
        self.clear_since_s = self.last_inference_s = None
        self.watchdog_reported = False

    def _accept_observation(self, candidates, now_s, ego_speed):
        self.last_reid_reject_reason = None
        self.last_reid_decision = None
        self.last_reid_metrics = {}
        if not candidates:
            self.pending_key = self.pending_obs = None
            self.pending_n = 0
            self.last_reid_reject_reason = "no_associated_candidate"
            self.last_reid_decision = "no_candidate"
            return None
        if self.last_obs is None:
            self.pending_key = self.pending_obs = None
            self.pending_n = 0
            self.last_reid_reject_reason = "no_episode_anchor"
            self.last_reid_decision = "no_anchor"
            return None
        direct = next((o for o in candidates if o.get("key") == self.track_key), None)
        if direct is not None and self._continuous(self.last_obs, direct, now_s, ego_speed):
            self.pending_key = self.pending_obs = None
            self.pending_n = 0
            self.last_reid_decision = "same_track"
            return direct

        reachable = []
        rejected = []
        for candidate in candidates:
            key = candidate.get("key")
            if self.pending_key == key and self.pending_obs is not None:
                continuous, reject_reason, metrics = self._reid_continuous(
                    self.pending_obs, candidate, now_s, ego_speed, self.MAX_INFERENCE_GAP_S)
                if continuous:
                    reachable.append((candidate, "pending", metrics))
                    continue
                rejected.append((reject_reason, metrics))
            continuous, reject_reason, metrics = self._reid_continuous(
                self.last_obs, candidate, now_s, ego_speed, self.REID_MAX_GAP_S)
            if continuous:
                reachable.append((candidate, "seed", metrics))
            else:
                rejected.append((reject_reason, metrics))

        candidate_ids = [candidate.get("key") for candidate in candidates]
        if len(reachable) != 1:
            self.pending_key = self.pending_obs = None
            self.pending_n = 0
            self.last_reid_decision = "rejected"
            if len(reachable) > 1:
                self.last_reid_reject_reason = "ambiguous_reid_candidates"
                self.last_reid_metrics = {
                    "reachable_track_ids": [item[0].get("key") for item in reachable],
                    "candidate_track_ids": candidate_ids,
                }
            elif rejected:
                self.last_reid_reject_reason, metrics = rejected[0]
                self.last_reid_metrics = dict(metrics)
                self.last_reid_metrics["candidate_track_ids"] = candidate_ids
                if len(candidate_ids) == 1:
                    self.last_reid_metrics["candidate_track_id"] = candidate_ids[0]
            else:
                self.last_reid_reject_reason = "no_reachable_reid_candidate"
                self.last_reid_metrics = {"candidate_track_ids": candidate_ids}
            return None
        candidate, candidate_kind, metrics = reachable[0]
        if candidate_kind == "pending" and self.pending_key == candidate.get("key"):
            self.pending_n += 1
        else:
            self.pending_key = candidate.get("key")
            self.pending_n = 1
        self.last_reid_metrics = dict(metrics)
        self.last_reid_metrics["candidate_track_id"] = candidate.get("key")
        self.last_reid_metrics["candidate_track_ids"] = candidate_ids
        self.pending_obs = {"key": candidate.get("key"), "Y": float(candidate["Y"]),
                            "Z": float(candidate["Z"]), "dY": float(candidate["dY"]),
                            "t": float(now_s)}
        if self.pending_n < self.REID_CONFIRM_N:
            self.last_reid_decision = "pending"
            return None
        self.track_key = candidate.get("key")
        self.history = []
        self.pending_key = self.pending_obs = None
        self.pending_n = 0
        self.enter_n = self.exit_n = 0
        self.last_reid_decision = "confirmed"
        return candidate

    def _moving_inward(self, y, now_s):
        past = next((item for item in self.history if now_s - item["t"] >= 1.0), None)
        if past is None:
            return True  # insufficient position history is UNKNOWN, never proof of clearance
        old_side, new_side = self._sign(past["Y"]), self._sign(y)
        if old_side == 0 or new_side != old_side:
            return True
        return abs(float(y)) < abs(float(past["Y"])) - 0.25

    def _release(self, reason):
        self.active = False
        self.phase = "IDLE"
        self.reason = reason
        self.event = "yield_guard_released"
        self.clear_since_s = None
        self.clear_n = 0
        self.pending_key = self.pending_obs = None
        self.pending_n = 0

    def update(self, *, now_s, dt, ego_speed, tracks, raw_hit_keys,
               fresh_inference, person_dets, occlusion_clear, ped_pad=0.35):
        """Update from planner perceptions only; track loss is UNKNOWN, not clearance evidence."""
        self.event = None
        now_s, dt = float(now_s), max(0.0, float(dt))
        self.last_update_s = now_s
        tracks = list(tracks or [])
        person_dets = list(person_dets or [])
        raw_hit_keys = set(raw_hit_keys or ())
        self.last_fresh_inference = bool(fresh_inference)
        self.last_associated_track_ids = []
        self.association_detection_indices = {}
        hit_obs = next((o for o in tracks if o.get("key") in raw_hit_keys), None)
        if not self.active and raw_hit_keys:
            self._begin(hit_obs, now_s)
        if not self.active:
            return self.snapshot()

        self.reason = "risk_or_clearance_unconfirmed"
        held_pred = max(0.0, float(self.held_range_m or 0.0) - max(0.0, float(ego_speed)) * dt)
        candidates = []
        for obs in tracks:
            associated_indices = [i for i, detection in enumerate(person_dets)
                                  if self._detection_associated(obs, detection)]
            if associated_indices:
                self.association_detection_indices[str(obs.get("key"))] = associated_indices
            if (len(associated_indices) == 1 and bool(obs.get("confirmed"))
                    and int(obs.get("misses", 1)) == 0
                    and self._finite(obs.get("Y")) and self._finite(obs.get("Z"))
                    and self._finite(obs.get("dY"))):
                candidate = dict(obs)
                candidate["association_detection_index"] = associated_indices[0]
                candidates.append(candidate)
        self.last_associated_track_ids = [obs.get("key") for obs in candidates]
        if not fresh_inference:
            self.last_reid_decision = "not_fresh_inference"
            self.last_reid_reject_reason = None
            self.last_reid_metrics = {}
        linked = self._accept_observation(candidates, now_s, ego_speed) if fresh_inference else None
        if linked is not None:
            self.held_range_m = min(held_pred, max(0.0, float(linked["Z"])))
            y, z = float(linked["Y"]), float(linked["Z"])
            inside = abs(y) < C.CORRIDOR_HALF + float(ped_pad) and 0.0 <= z <= 28.0
            if inside:
                self.enter_n += 1
                self.exit_n = 0
                if self.enter_n >= self.ENTRY_CONFIRM_N:
                    self.entered = True
                    self.phase = "CROSSING"
            else:
                self.enter_n = 0
                if self.entry_side is None and abs(y) >= C.CORRIDOR_HALF + 0.55:
                    self.entry_side = self._sign(y) or None
            self.history.append({"key": linked.get("key"), "Y": y, "Z": z, "t": now_s})
            self.history = self.history[-40:]
            self.last_obs = {"key": linked.get("key"), "Y": y, "Z": z,
                             "dY": float(linked.get("dY", 0.0)), "t": now_s}
            if (self.entered and self.entry_side is not None and not inside
                    and self._sign(y) == -self.entry_side
                    and abs(y) > C.CORRIDOR_HALF + 0.55 and 0.0 <= z <= 28.0):
                self.exit_n += 1
            else:
                self.exit_n = 0
            other_occupant = any(
                o.get("key") != linked.get("key") and self._finite(o.get("Y")) and self._finite(o.get("Z"))
                and abs(float(o["Y"])) < C.CORRIDOR_HALF + float(ped_pad) and 0.0 <= float(o["Z"]) <= 28.0
                for o in tracks
            ) or any(
                self._finite(d.get("Y")) and self._finite(d.get("Z"))
                and abs(float(d["Y"])) < C.CORRIDOR_HALF + float(ped_pad) and 0.0 <= float(d["Z"]) <= 28.0
                for d in person_dets
            )
            if self.exit_n >= self.EXIT_CONFIRM_N and not other_occupant:
                self._release("crossing_complete")
                return self.snapshot()
        else:
            self.held_range_m = held_pred

        corridor = C.CORRIDOR_HALF + float(ped_pad)
        raw_in_corridor = any(
            self._finite(d.get("Y")) and self._finite(d.get("Z"))
            and abs(float(d["Y"])) < corridor and 0.0 <= float(d["Z"]) <= 28.0
            for d in person_dets
        )
        track_in_corridor = any(
            self._finite(o.get("Y")) and self._finite(o.get("Z"))
            and abs(float(o["Y"])) < corridor and 0.0 <= float(o["Z"]) <= 28.0
            for o in tracks
        )
        other_fresh_tracks = [o for o in candidates if linked is None or o.get("key") != linked.get("key")]
        unknown_detections = bool(person_dets) and (
            linked is None or any(not self._position_close(linked, d) for d in person_dets)
        )
        linked_clear = False
        if linked is not None:
            y, z = float(linked["Y"]), float(linked["Z"])
            linked_clear = (abs(y) > C.CORRIDOR_HALF + 0.55 and not self._moving_inward(y, now_s)
                            and not track_in_corridor)
        clear_candidate = (bool(occlusion_clear) and not raw_hit_keys and not raw_in_corridor
                           and not track_in_corridor and not other_fresh_tracks and not unknown_detections
                           and linked_clear)

        if fresh_inference:
            if self.last_inference_s is not None and now_s - self.last_inference_s > self.MAX_INFERENCE_GAP_S:
                self.clear_since_s = None
                self.clear_n = 0
            if clear_candidate:
                if self.clear_since_s is None:
                    self.clear_since_s = now_s
                    self.clear_n = 1
                else:
                    self.clear_n += 1
                if (now_s - self.clear_since_s >= self.CLEAR_DWELL_S
                        and self.clear_n >= self.CLEAR_MIN_INFERENCES):
                    self._release("perception_clear_dwell")
                    return self.snapshot()
            else:
                self.clear_since_s = None
                self.clear_n = 0
            self.last_inference_s = now_s

        age = max(0.0, now_s - float(self.started_s if self.started_s is not None else now_s))
        if self.watchdog_reported:
            self.phase = "DEGRADED"
            self.reason = "perception_uncertain_timeout"
        elif age >= self.WATCHDOG_S:
            self.phase = "DEGRADED"
            self.reason = "perception_uncertain_timeout"
            self.event = "yield_guard_watchdog_expired"
            self.watchdog_reported = True
        elif self.phase != "DEGRADED" and self.entered:
            self.phase = "CROSSING"
        elif self.phase != "DEGRADED" and self.clear_since_s is not None:
            self.phase = "CLEAR_VERIFY"
        elif self.phase != "DEGRADED":
            self.phase = "PENDING"
        return self.snapshot()

    def snapshot(self):
        age = None if self.started_s is None else max(
            0.0, float(self.last_update_s if self.last_update_s is not None else self.started_s) - self.started_s)
        return {"active": bool(self.active), "should_brake": bool(self.active),
                "phase": self.phase, "reason": self.reason, "event": self.event,
                "age_s": age, "track_key": self.track_key,
                "held_range_m": self.held_range_m,
                "entered_corridor": bool(self.entered), "clear_inferences": int(self.clear_n),
                "fresh_inference": bool(self.last_fresh_inference),
                "associated_candidate_track_ids": list(self.last_associated_track_ids),
                "association_detection_indices": dict(self.association_detection_indices),
                "reid_candidate_track_id": self.pending_key,
                "reid_pending_count": int(self.pending_n),
                "reid_decision": self.last_reid_decision,
                "reid_reject_reason": self.last_reid_reject_reason,
                "reid_motion": dict(self.last_reid_metrics)}


class Controller:
    def __init__(self, cruise=10.0, commands=(), occlusion_limit=True, nav_dist=None):
        self.cruise, self.commands, self.occlusion_limit = cruise, list(commands), occlusion_limit
        # R7: coarse turn-by-turn distance per command ("next bus stop in ~190 m"), given once when the command is issued.
        # Not a map / pose: rounded to 10 m with +-15 % error; the controller only dead-reckons it with its own odometry.
        self.nav_dist = dict(nav_dist or {})
        self.nav_odo0 = 0.0
        self.jump_hist = deque(maxlen=3)          # R7: (odo, Z) of consecutive jumped line candidates (planner gate)
        self.line_hist = deque(maxlen=3)          # R7: (odo, Z) of the last consecutive line candidates
        self.lane = LaneDetector()
        self.tracker, self.peds = Tracker(), PedTracker()
        self.side, self.n_frame, self.cutin = Tracker(), 0, None      # R7-3 side-vehicle tracker, frame counter, cut-in track
        self.pid = PID(0.8, 0.1, 0.05)
        self.state = "CRUISE"
        self.stop_d = self.cw_d = self.occ_d = None
        self.occ_miss = 0
        self.occ_bh = deque(maxlen=8)            # R8-11: (camera pose, far-blob bearing spans) of the last 8 frames
        self.occ_gh = deque(maxlen=4)            # R8-10: ground positions of the occluder blobs of the last 4 frames
        self.occ_hist = deque(maxlen=5)          # occluder M-of-N: 3 of last 5 frames
        self.gm, self.steer_prev, self.odo = GroundMotion(), 0.0, 0.0
        self.pkf, self.pitch_est = PitchKF(hz=C.OPTS["pitch_kf_hz"], dt=C.DT), None
        self.bgp = BackgroundProfile()
        self.alt, self.box_hist, self.box = False, deque(maxlen=5), None     # S6 alternate stop (box occupied)
        self.box_occ = (1.0, 0.0, 0)                                          # (min, max, n) of valid occupancy readings (debug)
        self.t_stopped, self.clear_n, self.departed, self.s5 = 0.0, 0, False, (0, 0)   # S5 boarding / departure
        self.dbg = {}
        self._s2_yield_guard = S2YieldGuard()
        self._s2_yield_guard_enabled = False
        self._s2_yield_guard_prev_enabled = False
        self._s2_yield_guard_next_track_key = 1

    def _s2_guard_track_key(self, track):
        key = getattr(track, "_s2_yield_guard_track_key", None)
        if key is None:
            key = self._s2_yield_guard_next_track_key
            self._s2_yield_guard_next_track_key += 1
            track._s2_yield_guard_track_key = key
        return key

    def _yellow_rule(self, img, center, jkap, out_center=None):
        """R15 right-hand-traffic invariant (OPTS["yellow_rule"], CARLA): for YEL_POST_M after a junction TURN ends (and
        during REACQ) the lane centre must lie at least LANE_W/2 - YEL_TOL to the RIGHT of a seen yellow centre line
        (perception.centerline). CARLA R15 route_ppt t 37-44 s: the left turn ended in the oncoming lane with the
        yellow line at Y -4.4 m (overlay_040) and the lane fit followed the left road edge onto the sidewalk. When
        violated for YEL_N frames the fit is rejected and the bus steers on the yellow line - LANE_W/2 (its own lane) at
        <= YEL_V m/s. Returns (centre, v cap or None).
        R16 (CARLA R16 route9 t 28-56 s, overlay_044: yellow double line on the bus's RIGHT, gt +2.6 m): the rule was
        skipped whenever the junction steered (jkap: HOLD / REACQ heading hold, which held a heading 15 deg left of the
        road) and its frame count restarted at every HOLD frame. Now it runs in HOLD / REACQ too (not in TURN) on the raw
        lane fit (center; out_center = what to return when it does not fire); when it fires the held junction heading is
        reset to the yellow line's heading, so the next HOLD does not steer back into the oncoming lane."""
        out_center = center if out_center is None else out_center
        js = self.jn.state
        if getattr(self, "_jprev", None) == "TURN" and js != "TURN":
            self.yel_odo = self.odo
        self._jprev = js
        self.yel_v = None
        if js == "TURN" or not (js == "REACQ" or self.odo - getattr(self, "yel_odo", -1e9) <= YEL_POST_M):
            self.yel_n = 0
            return out_center, None
        yl = centerline.yellow_line(img)
        bad = yl is not None and (yl["y8"] < 0.0 if center is None else     # R16: no fit: only a yellow line on the right
                                  float(np.polyval(center, 8.0)) > yl["y8"] - C.LANE_W / 2 + YEL_TOL)
        self.yel_n = getattr(self, "yel_n", 0) + 1 if bad else 0
        self.dbg_yellow = None if yl is None else round(yl["y8"], 2)
        if self.yel_n < YEL_N:
            return out_center, None
        self.lane.fits, self.lane.hold_conf, self.lane.center = [None, None], [0.0, 0.0], None   # search afresh
        if hasattr(self, "jpsi"):                               # R16: the road runs along the yellow line
            h = self.jpsi + math.atan(yl["slope"])
            self.jn.psi_tgt = h
            self.jn.road_psi, self.jn.road_odo, self.jn.road_rej = h, self.odo, 0
        return np.array([0.0, yl["slope"], yl["y8"] - 8.0 * yl["slope"] - C.LANE_W / 2]), YEL_V

    def stop_lane_ok(self):
        """R16: the bus may stop at a route bus stop only in a validated lane: a valid lane fit (junction.lane_valid), the
        junction (if on) in LANE and the yellow rule not violated (CARLA R16 route9 t 41.5-56 s: stopped in the
        oncoming lane)."""
        if C.OPTS.get("wp_head") == "active":
            wp_last = getattr(self, "_wp_last", None)
            return wp_last is not None and abs(wp_last["steer"]) < 0.28
        if not junction.lane_valid(self.lane.center, self.lane.conf):
            return False
        if hasattr(self, "jn") and self.jn.state != "LANE":
            return False
        return getattr(self, "yel_n", 0) < YEL_N

    def _depart_logic(self, side, dt):
        """S5: at the stop, depart only when the mirror camera shows no passenger blob in the door area and no vehicle in
        the adjacent lane behind/beside for DEPART_CLEAR_S, after a minimum dwell of DWELL_MIN_S."""
        self.t_stopped += dt
        if C.OPTS.get("stopgo"):
            self._stopgo_depart(dt, side)
            return
        if side is None or "depart_when_boarded" not in self.commands:
            return
        pax, veh = mirror.detect(side)
        self.s5 = (len(pax), len(veh))
        self.clear_n = self.clear_n + 1 if not pax and not veh else 0
        if veh:
            self.veh_seen = True          # a passing car leaves the rear-facing view beside the bus: hold longer (objects do not jump)
        need = VEH_CLEAR_S if getattr(self, "veh_seen", False) else DEPART_CLEAR_S
        if self.t_stopped >= DWELL_MIN_S and self.clear_n * dt >= need:
            self.state, self.departed, self.stop_d = "CRUISE", True, None
            self.commands = [c for c in self.commands if c not in ("stop_at_next_bus_stop", "depart_when_boarded")]

    def _stopgo_depart(self, dt, side=None):
        """M2 OPTS stopgo: STOPPED here means stopped at the bus stop of the stop order (the stop-position label); depart by
        control/stopgo.StopGo (dwell rule), vetoed only by vision: the last frame's lead vehicle track, confirmed
        pedestrian tracks in the corridor (stopgo.path_blocked) and, with a mirror image, the S5 door/adjacent-lane blobs."""
        from .stopgo import StopGo, path_blocked
        if getattr(self, "stopgo", None) is None:
            self.stopgo = StopGo()
            self.stopgo.step(0.0, 0.0, True, False)
        lead = self.tracker.lead()
        veh = [dict(Z=lead.Z)] if lead is not None else []
        peds = [dict(Z=t.Z, Y=t.Y) for t in self.peds.confirmed()]
        if C.OPTS.get("stopgo_yolo"):                      # HYBRID: this frame's YOLO11n ego-lane vehicles / corridor persons
            yv, yp = self._yolo_now()
            veh += yv; peds += yp
        blocked, self.stopgo_why = path_blocked(veh, peds)
        if side is not None:
            pax, veh_m = mirror.detect(side)
            if pax or veh_m:
                blocked = True; self.stopgo_why = self.stopgo_why + [("mirror", (len(pax), len(veh_m)))]
        if self.stopgo.step(dt, 0.0, True, blocked) == "GO":
            self.state, self.departed, self.stop_d, self.stopgo = "CRUISE", True, None, None
            self.commands = [c for c in self.commands if c not in ("stop_at_next_bus_stop", "depart_when_boarded")]

    LEAD_GATE_N, LEAD_GATE_IOU = 5, 0.3

    def _yolo_now(self):
        """HYBRID: (ego-lane vehicles, corridor-frame persons) of YOLO11n on the current frame (reused when det_backend is
        yolo / yolo11n, else one extra detect_all pass)."""
        from ..perception import dl_detector
        if getattr(self, "_yolo_dets", None) is None:
            img, center, y_h = getattr(self, "_frame", (None, None, C.CY))
            if img is None:
                return [], []
            c = np.asarray(center, float) if center is not None else np.zeros(3)
            v, p, _ = dl_detector.detect_all(img, c, y_h, None)
            self._yolo_dets = (v, [dict(q, Y=q["Y"] - float(np.polyval(c, q["Z"]))) for q in p])
        return list(self._yolo_dets[0]), list(self._yolo_dets[1])

    def _lead_yolo_gate(self, lead, img, center, y_h):
        """HYBRID lead_yolo_gate: keep a tracker lead only if a YOLO11n ego-lane vehicle box overlapped its box (IoU >=
        LEAD_GATE_IOU) in one of the last LEAD_GATE_N frames (10 frames when lead.Z < 9.0 m)."""
        from ..perception.tracker import iou
        yv, _ = self._yolo_now()
        hist = getattr(self, "_lead_gate_hist", None)
        if hist is None:
            hist = self._lead_gate_hist = deque(maxlen=max(self.LEAD_GATE_N, 10))
        hist.append(lead is not None and any(iou(lead.box, d["box"]) >= self.LEAD_GATE_IOU for d in yv))
        self.lead_gate_dbg = dict(lead=lead is not None, yolo_match=bool(hist[-1]))
        ok = any(hist) if (lead is not None and lead.Z < 9.0) else any(list(hist)[-self.LEAD_GATE_N:])
        return lead if (lead is not None and ok) else None

    # ---------------- R8-4b: traffic light ----------------
    TL_N, TL_M, TL_LOST = 5, 3, 20     # 3-of-5 colour persistence; 20 frames (1 s) without a lamp -> no light
    A_TL, A_TL_Y = 1.6, 2.5            # stop profile [m/s^2]; yellow: stop only if the line is reachable at <= 2.5 m/s^2
    TL_MARGIN = 1.0                    # stop with the bus front 1 m before the line (never on it)
    TL_SIG_OFF = 15.0                  # fallback before the line is seen: line ~15 m before a far-side signal

    def _tl_logic(self, img, v, dt, center, y_h):
        """Returns (cand_v or None, a_ff or None). Stop target = stop line (IPM row, blended with odometry);
        fallback lamp range - TL_SIG_OFF until the line is measured."""
        st = self.tl
        fsd = bool(C.OPTS.get("fsd_smooth"))
        if st["d"] is not None:
            st["d"] -= v * dt
        cool_t = max(0.0, st.get("cool_t", 0.0) - dt)
        st["cool_t"] = cool_t
        cool_odo = st.get("cool_odo")
        if cool_odo is not None:
            st["cool_age"] = st.get("cool_age", 0.0) + dt
            if self.odo >= cool_odo or st["cool_age"] >= 12.0:
                cool_odo = st["cool_odo"] = None
                st["cool_age"] = 0.0
        if cool_t > 0.0 or cool_odo is not None:
            st["hist"].clear()
            st.update(col=None, lost=0, d=None, meas=False, go=False, held=0.0, noev=0.0, box=None)
            return None, None
        det = dl_detector.detect_tl_yolo(img, y_h) if C.OPTS["det_backend"] == "yolo11n" else detect_tl(img, y_h)
        # In FSD smooth mode, ignore perpendicular cross-street traffic lights while mid-turn inside an intersection
        if fsd and det is not None and abs(self.steer_prev) > 0.16 and v > 2.2:
            det = None
        st["box"] = det["box"] if det else None
        st["hist"].append(det["color"] if det else None)
        st["lost"] = 0 if det else st["lost"] + 1
        cnt = {c: st["hist"].count(c) for c in ("red", "yellow", "green")}
        best = max(cnt, key=cnt.get)
        prev = st["col"]
        tl_m = 4 if fsd else self.TL_M
        tl_lost = 12 if fsd else self.TL_LOST
        if cnt[best] >= tl_m:
            st["col"] = best
        elif st["lost"] >= tl_lost:
            st["col"] = None
        col = st["col"]
        if C.OPTS.get("tl_noev_s") or C.OPTS.get("tl_hold_max_s"):   # R15 (CARLA_OPTS): stop-hold timeouts
            ev = det is not None and det["color"] in ("red", "yellow")
            st["noev"] = 0.0 if ev else st.get("noev", 0.0) + dt
            st["held"] = st.get("held", 0.0) + dt if (col in ("red", "yellow") and v < 0.3) else 0.0
            noev_hit = bool(C.OPTS.get("tl_noev_s") and st["noev"] >= C.OPTS["tl_noev_s"])
            hold_hit = bool(C.OPTS.get("tl_hold_max_s") and st["held"] >= C.OPTS["tl_hold_max_s"])
            if col in ("red", "yellow") and (noev_hit or hold_hit):
                st["hist"].clear()
                st.update(col=None, lost=0, held=0.0, noev=0.0, released=st.get("released", 0) + 1)
                if hold_hit:
                    st["cool_t"] = 6.0
                    st["cool_odo"] = self.odo + 15.0
                    st["cool_age"] = 0.0
                col = None
        if col not in ("red", "yellow"):
            st.update(d=None, meas=False, go=False)
            return None, None
        if st["go"]:                       # committed through yellow: keep going until the light is green / gone
            return None, None
        lc = (lambda Z: ground_to_pixel(Z, np.polyval(center, Z))[0]) if center is not None else None
        line = detect_stop_line(img, lc, y_h)
        Zs = det["Z"] if det else None
        if line is not None and line[1] > 5.5 and (Zs is None or line[1] < Zs - 3.0):
            if not st["meas"] or st["d"] is None:
                st["d"], st["meas"] = line[1], True
            elif abs(line[1] - st["d"]) < 3.0:
                st["d"] = 0.5 * st["d"] + 0.5 * line[1]
        elif not st["meas"] and Zs is not None:
            z0 = max(Zs - self.TL_SIG_OFF, 0.0)
            st["d"] = z0 if st["d"] is None else 0.5 * st["d"] + 0.5 * z0
        if st["d"] is None:
            return None, None
        if col == "yellow" and prev != "yellow" and not st["go"]:
            st["go"] = st["d"] < v * v / (2 * self.A_TL_Y)        # cannot stop comfortably -> proceed through yellow
        if st["go"]:
            return None, None
        d = st["d"] - self.TL_MARGIN
        if fsd and d < -1.0 and v > 2.0:
            # Already past the stop line while moving -> clear cleanly instead of slamming mid-junction
            st.update(col=None, d=None, meas=False, go=False)
            return None, None
        a_ff = -v * v / (2 * max(d, 0.05)) if d <= v * v / (2 * self.A_TL) + 0.5 else None
        if fsd and a_ff is not None and d > 4.0:
            a_ff = max(a_ff, -2.8)
        if C.OPTS.get("tl_ff_min_v") and v < C.OPTS["tl_ff_min_v"] and d > 0.0:
            a_ff = None
        return math.sqrt(2 * self.A_TL * max(d, 0.0)), a_ff

    def _stop_logic(self, img, v, dt, center, y_h):
        sign = detect_sign(img)
        line = a_ff = None
        if sign is not None and self.state == "CRUISE":
            self.state = "APPROACH"
        if self.state != "APPROACH":
            return sign, line, a_ff
        lc = (lambda Z: ground_to_pixel(Z, np.polyval(center, Z))[0]) if center is not None else None
        line = detect_stop_line(img, lc, y_h)
        line = self._gate_line(line)
        if self.stop_d is not None:
            self.stop_d -= v * dt
        if C.OPTS["s6_alt"]:
            ob = self.box = box_occupancy(img, center)
            ok = ob is not None and ob["occ"] is not None and 6.5 < ob["Zs"] < 17.5   # whole box in the IPM, edge unclipped
            if ok:
                self.box_hist.append(ob["occ"] > OCC_THR)
                self.box_occ = (min(self.box_occ[0], ob["occ"]), max(self.box_occ[1], ob["occ"]), self.box_occ[2] + 1)
                if not self.alt and sum(self.box_hist) >= 3:        # M-of-N 3/5 -> box blocked
                    self.alt = True
                if self.alt and ob["Zo"] is not None:               # alternate target: obstacle start - D0
                    meas = ob["Zo"] - D0
                    if self.stop_d is None or not getattr(self, "alt_meas", False):   # first alt measurement replaces the line target
                        self.stop_d, self.alt_meas = meas, True
                        self.alt_g = [meas + self.odo]
                    elif abs(self.stop_d - meas) < 1.5:      # later ones must agree with odometry (objects do not jump)
                        if C.OPTS["alt_avg"]:   # R8-15: mean ground position (meas + odo) of all accepted measurements:
                            self.alt_g.append(meas + self.odo)   # IPM range error from the 0.7 Hz pitch oscillation
                            self.stop_d = float(np.mean(self.alt_g)) - self.odo   # (+-0.5 m at 10-15 m) averages out
                        else:
                            self.stop_d = 0.5 * self.stop_d + 0.5 * meas
        if self.alt:
            line = None
        elif line is not None and line[1] > 5.5:
            self._blend_line(line[1])
        elif self.stop_d is None and sign is not None:
            self.stop_d = sign[1]
            exp = self._nav_expect()
            if exp is not None and abs(sign[1] - exp[0]) > exp[1]:   # R7: sign-size range (1 m sign = 2-4 px far out)
                self.stop_d = exp[0]                                 # outside the nav window -> start from the nav estimate
        if self.stop_d is not None:
            if self.stop_d <= v * v / (2 * A_STOP) + 0.5:
                a_ff = -v * v / (2 * max(self.stop_d, 0.05))
            if (self.stop_d < 0.05 or v < 0.05) and self.stop_d < 1.0:
                self.state = "STOPPED"
        return sign, line, a_ff

    def _blend_line(self, z):
        """Blend a stop-line range into stop_d. R7 stop_jump_gate: a range that disagrees with the odometry-propagated
        estimate by more than JUMP_TOL is held back; 3 consecutive held-back ranges at one ground position (odo + Z within
        CONS_TOL + one row of range quantisation) replace stop_d (the earlier estimate, e.g. sign size, was wrong)."""
        if self.stop_d is None:
            self.stop_d = z
            return
        if C.OPTS.get("stop_jump_gate") and abs(z - self.stop_d) > JUMP_TOL_ABS + JUMP_TOL_REL * self.stop_d:
            self.jump_hist.append((self.odo, z))
            g = [od + zz for od, zz in self.jump_hist]
            if len(g) == 3 and max(g) - min(g) <= CONS_TOL + z ** 2 / (C.F * C.CAM_H):
                self.stop_d = z
                self.jump_hist.clear()
            return
        self.jump_hist.clear()
        self.stop_d = 0.5 * self.stop_d + 0.5 * z

    def _nav_expect(self):
        """R7: (expected distance to the stop = D_cmd - odometry since the command, window half-width) or None."""
        if not C.OPTS.get("stop_nav_gate") or "stop_at_next_bus_stop" not in self.nav_dist:
            return None
        d_cmd = self.nav_dist["stop_at_next_bus_stop"]
        return d_cmd - (self.odo - self.nav_odo0), NAV_TOL_REL * d_cmd + NAV_TOL_ABS

    def _gate_line(self, line):
        """R7 gates on a stop-line candidate (y_b, Z): turn-by-turn distance window, 3-frame ground consistency."""
        o = C.OPTS
        exp = self._nav_expect()
        if line is not None and exp is not None and abs(line[1] - exp[0]) > exp[1]:
            line = None
        if o.get("stop_consist"):
            if line is None:
                self.line_hist.clear()
                return None
            self.line_hist.append((self.odo, line[1]))
            if len(self.line_hist) < 3:
                return None
            g = [od + z for od, z in self.line_hist]          # ground position of the band in odometry coordinates
            tol = CONS_TOL + line[1] ** 2 / (C.F * C.CAM_H)    # + one image row of range quantisation at Z
            if max(g) - min(g) > tol:
                return None
        return line

    def _hold_right(self, margin):
        """R17 CARLA_OPTS hold_right_m: in junction HOLD (heading hold on odometry, no lane-centre feedback) keep the
        vision-measured gap between the bus's right side and the right line / curb fit at X C_NEAR >= margin: curvature
        K_BND per metre short, steering left, capped at BND_MAX (CARLA R17 route9 t 104.5-108.75 s: HOLD between a left
        and a right turn held jpsi -110 deg while GT lat went -0.73 -> -2.95 m into the curb; no GT used here)."""
        f = self.lane.fits[1] if getattr(self.lane, "fits", None) is not None else None
        if f is None:
            return 0.0
        yr = float(np.polyval(f, junction.C_NEAR))
        if not -BND_YMAX < yr < 0.0:                          # not a line on the bus's right
            return 0.0
        return min(K_BND * max(margin - (-yr - C.BUS_HALF_W), 0.0), BND_MAX)

    def _on_sidewalk(self, t):
        """R16 ped_far_gate: a still track (|dY| <= 0.3 m/s) more than SIDEWALK_M beyond the lane's right line (a
        two-line fit: the line pair of the bus's own lane, the curb lies beyond it) is on the curb / sidewalk."""
        f = self.lane.fits[1] if getattr(self.lane, "pair_w", None) is not None else None
        if f is None or abs(t.dY) > 0.3 or t.Z <= 0.0:
            return False
        return t.Y < float(np.polyval(f, max(t.Z, 6.0))) - SIDEWALK_M

    def _s2_note_ped_risk(self, t, hit, reason, t_enter, t_arr):
        """S2-only observational snapshot; callers guard this so normal runs do no diagnostic copying."""
        try:
            self._s2_diag_risk[id(t)] = {
                "raw_hit": bool(hit), "reason": reason,
                "t_enter_s": t_enter, "t_arrival_s": t_arr,
                "range_m": t.Z, "lateral_m": t.Y, "lateral_speed_mps": t.dY,
                "approach_frames": getattr(t, "appr_n", 0),
            }
        except Exception as exc:
            self._s2_diag_error = f"{type(exc).__name__}: {exc}"

    def _s2_note_ped_latch(self, t, raw_hit, effective_active, latch_enabled, last_hit_before, reason):
        try:
            self._s2_diag_latches[id(t)] = {
                "raw_conflict": bool(raw_hit), "effective_active": bool(effective_active),
                "latch_enabled": bool(latch_enabled), "last_hit_before": last_hit_before,
                "last_hit_frames": getattr(t, "last_hit", None), "reason": reason,
            }
        except Exception as exc:
            self._s2_diag_error = f"{type(exc).__name__}: {exc}"

    def _ped_conflict(self, t, v):
        """Corridor |Y| < 1.75 m. Approaching = moving toward it faster than 0.4 m/s (0.3 m/s inside a crosswalk caution
        zone). Within stopping distance + 3 m an approaching pedestrian always wins (wait until it has cleared);
        farther away compare t_enter/t_exit with the bus arrival t_arrive = Z/v."""
        diag = bool(getattr(self, "_s2_diag_enabled", False))
        Y, dY, Z = t.Y, t.dY, t.Z
        t_arr = Z / max(v, 0.5)
        if C.OPTS.get("ped_behind_gate") and Z < 0.0 and (abs(Y) >= C.CORRIDOR_HALF or C.OPTS.get("ped_far_gate")):
            if diag:
                self._s2_note_ped_risk(t, False, "behind_gate", float("inf"), t_arr)
            return False, float("inf"), t_arr   # R14-6 (CARLA_OPTS): a track the bus front has passed (Z < 0, beside the
                                                # corridor) is a coasting Kalman: CARLA R14 route_ppt t 3.7-4.65 s and
                                                # 6.75-7.1 s braked -5 m/s^2 on Z -2.4..-9.1 m, Y -4.7..-2.6 m, frozen dY
                                                # 2.24 / 1.74 m/s (a parked car on the right); braking cannot help there
                                                # R16 ped_far_gate: any Y (CARLA R16 route9 t 7-12 s: Z -1.5..-7.7 m,
                                                # Y -1.35 m, a coasting track under / behind the bus held the brake)
        if C.OPTS.get("ped_far_gate") and (getattr(t, "green", 0.0) > GREEN_MAX or self._on_sidewalk(t)):
            if diag:
                self._s2_note_ped_risk(t, False, "far_object_gate", float("inf"), t_arr)
            return False, float("inf"), t_arr   # R16: a plant (green box; CARLA R16 route9 overlay_068) or a still object
            #                                     beyond the right road edge
        ped_pad = float(C.OPTS.get("ped_corridor_pad", 0.35))
        fsd = bool(C.OPTS.get("fsd_smooth"))
        if abs(Y) < C.CORRIDOR_HALF + ped_pad and 0.0 <= Z <= 28.0:
            if diag:
                self._s2_note_ped_risk(t, True, "inside_corridor_and_range", 0.0, t_arr)
            return True, 0.0, t_arr
        if fsd and abs(Y) > 4.2:
            # Far sidewalk / opposite curb: ignore unless genuinely sprinting straight into our path
            if Y * dY < 0 and abs(dY) >= 0.60:
                t.appr_n = getattr(t, "appr_n", 0) + 1
                t_enter = (abs(Y) - C.CORRIDOR_HALF) / abs(dY)
                t_exit = (abs(Y) + C.CORRIDOR_HALF) / abs(dY)
                if t.appr_n >= 4 and t_enter <= 2.2 and t_enter < t_arr + 1.2 and t_exit > t_arr - 0.5:
                    if diag:
                        self._s2_note_ped_risk(t, True, "far_sidewalk_arrival_window_match", t_enter, t_arr)
                    return True, t_enter, t_arr
                if diag:
                    self._s2_note_ped_risk(t, False, "far_sidewalk_arrival_window_miss", t_enter, t_arr)
            else:
                t.appr_n = 0
                if diag:
                    self._s2_note_ped_risk(t, False, "far_sidewalk_not_approaching", float("inf"), t_arr)
            return False, float("inf"), t_arr
        far = C.OPTS.get("ped_far_gate") and abs(Y) - C.CORRIDOR_HALF > APPR_GAP
        if C.OPTS.get("ped_far_gate"):          # R15 (CARLA_OPTS): a pole / lamp post / bollard is tall and thin
            bx = getattr(t, "box", None)
            if bx is not None and bx[3] > 0 and bx[2] / bx[3] < POLE_AR:
                if diag:
                    self._s2_note_ped_risk(t, False, "pole_aspect_gate", float("inf"), t_arr)
                return False, float("inf"), t_arr
        thr = (0.42 if fsd else 0.3) if self._in_cw_zone(t) else (0.45 if fsd else 0.4)
        if Y * dY < 0 and abs(dY) > thr:
            t.appr_n = getattr(t, "appr_n", 0) + 1
            if fsd and abs(Y) > C.CORRIDOR_HALF + 0.35:
                # Ignore curve-induced apparent lateral velocity of sidewalk bystanders while steering hard through a turn
                if abs(self.steer_prev) > 0.14 and abs(Y) > C.CORRIDOR_HALF + 0.65:
                    if diag:
                        self._s2_note_ped_risk(t, False, "curve_steer_gate", float("inf"), t_arr)
                    return False, float("inf"), t_arr
                if t.appr_n < (3 if abs(Y) > C.CORRIDOR_HALF + 0.65 else 2):
                    if diag:
                        self._s2_note_ped_risk(t, False, "approach_confirmation_pending", float("inf"), t_arr)
                    return False, float("inf"), t_arr
            st = getattr(t, "st", None) if C.OPTS["ped_static"] and abs(Y) > C.CORRIDOR_HALF else None
            if st is not None and st[0] / st[1] < ST_CHI:   # R8-9: last 0.6 s of bearings fit a standing pedestrian
                if diag:
                    self._s2_note_ped_risk(t, False, "static_pedestrian_gate", float("inf"), t_arr)
                return False, float("inf"), t_arr          #   (Kalman dY from pitch-noisy range is not an approach)
            if (C.OPTS.get("ped_young_wait") and C.OPTS["ped_static"] and st is None
                    and abs(Y) - C.CORRIDOR_HALF > APPR_GAP):
                if diag:
                    self._s2_note_ped_risk(t, False, "young_track_wait_gate", float("inf"), t_arr)
                return False, float("inf"), t_arr
            yf = getattr(t, "yfit", None) if C.OPTS["ped_ytrend"] else None
            if yf is not None and Y * yf > -YT_THR * abs(Y):
                if diag:
                    self._s2_note_ped_risk(t, False, "lateral_trend_gate", float("inf"), t_arr)
                return False, float("inf"), t_arr
            if (C.OPTS["ped_ytrend"] and C.OPTS["ped_ytrend_young"] and yf is None
                    and abs(Y) - C.CORRIDOR_HALF > APPR_GAP):
                if diag:
                    self._s2_note_ped_risk(t, False, "young_lateral_trend_wait_gate", float("inf"), t_arr)
                return False, float("inf"), t_arr
            t_enter = (abs(Y) - C.CORRIDOR_HALF) / abs(dY)
            t_exit = (abs(Y) + C.CORRIDOR_HALF) / abs(dY)
            if C.OPTS["ped_appr_persist"] and t.appr_n < APPR_N and abs(Y) - C.CORRIDOR_HALF > APPR_GAP:
                if diag:
                    self._s2_note_ped_risk(t, False, "approach_persistence_pending", t_enter, t_arr)
                return False, t_enter, t_arr
            if Z < v * v / (2 * A_PED) + D_PED_STOP + 3.0 and not far:
                if fsd and abs(Y) > C.CORRIDOR_HALF + 1.0 and t_enter > 2.5:
                    if diag:
                        self._s2_note_ped_risk(t, False, "stopping_zone_entry_too_late", t_enter, t_arr)
                    return False, t_enter, t_arr
                if diag:
                    self._s2_note_ped_risk(t, True, "approaching_inside_stopping_zone", t_enter, t_arr)
                return True, t_enter, t_arr
            risk = t_enter < t_arr + (1.5 if fsd else 2.0) and t_exit > t_arr - (0.5 if fsd else 1.0)
            if diag:
                self._s2_note_ped_risk(t, risk, "arrival_window_match" if risk else "arrival_window_miss", t_enter, t_arr)
            return risk, t_enter, t_arr
        t.appr_n = 0
        if diag:
            self._s2_note_ped_risk(t, False, "not_approaching", float("inf"), t_arr)
        return False, float("inf"), t_arr

    def _side_vehicles(self, occ, center, v, dt, res=None):
        """R7-3 S9. Occluder-type blobs (upright, >= 1 m wide, beside the corridor) are tracked with the same Kalman tracker.
        Own speed = ego odometry + Kalman dZ after 10 matches. Lateral: outer rear corner relative to the lane centre at Z.
        R7-3b: a lateral sample is kept only if the blob's bottom-rows metric width is within max(0.35 m, 25 %) of the
        median of the track's last 5 widths (a partial / split blob moves the outer corner by up to 1.5 m); dY = Theil-Sen
        slope (median of pairwise slopes, pairs >= 0.25 s apart) over the last 20 kept samples (1 s). Returns the occluder list without blobs explained by
        moving traffic (the parked-car sight-distance limit is not applied to traffic that moves); a held occlusion
        distance is retracted once a confirmed moving side vehicle explains it; sets self.cutin to a moving track
        entering the corridor."""
        dets = [dict(box=oc["box"], Z_ground=oc["Z"], Y=oc["Y_out"] - float(np.polyval(center, oc["Z"])), W=oc["W_b"],
                     M=contact_motion(res, oc["box"]), r=oc["Y_out"] / max(oc["W_b"], 1e-3), Zr=oc["Z"] / max(oc["W_b"], 1e-3))
                for oc in occ if oc["Z"] is not None]
        self.side.update(dets, dt, (), v, False)
        tnow, best = self.n_frame * dt, None
        for t in self.side.tracks:
            if not hasattr(t, "Yh"):
                t.Yh, t.Vh, t.moving, t.cut, t.cut_n, t.dY = deque(maxlen=20), deque(maxlen=10), False, False, 0, 0.0
                t.Wh, t.Mh, t.img_moving = deque(maxlen=5), deque(maxlen=M_N), None
            if t.misses == 0:
                d = next((d for d in dets if d["box"] == t.box), None)
                if d is not None:
                    t.Wh.append(d["W"])
                    wm = float(np.median(t.Wh))
                    if len(t.Wh) < 3 or abs(d["W"] - wm) < max(W_TOL, 0.25 * wm):
                        y = d["Y"]
                        if C.OPTS["cutin_wy"]:          # R8-4a: lateral in widths (pixel ratio, pitch-free) x long-term width
                            if not hasattr(t, "Wl"):
                                t.Wl = deque(maxlen=40)
                            t.Wl.append(d["W"])
                            wr = float(np.median(t.Wl))
                            y = d["r"] * wr - float(np.polyval(center, d["Zr"] * wr))
                        t.Yh.append((tnow, y))
                        if C.OPTS["side_scale"]:        # R8-5b: pixel width (pitch-free) for the scale rate
                            if not hasattr(t, "Sh"):
                                t.Sh = deque(maxlen=SCALE_N)
                            t.Sh.append((tnow, math.log(max(d["box"][2], 1)), v))
                    t.Vh.append(v + t.dZ)                      # own speed = ego odometry + range rate
                    if d["M"] is not None and t.Z < PARK_Z:      # R8-3: contact motion is only reliable inside PARK_Z (24 m)
                        t.Mh.append(d["M"])
                        if d["M"] <= M_LO:
                            t.park_n = getattr(t, "park_n", 0) + 1
            vo = float(np.median(t.Vh)) if len(t.Vh) >= 10 and t.hits >= 10 else None   # median of the last 10 matches
            if C.OPTS["cutin_img_motion"]:              # R7-3c: moving/parked from the image (contact edge vs ground)
                if len(t.Mh) >= 3:
                    mm = float(np.median(t.Mh))
                    if mm >= M_HI and (vo is None or vo > 1.8):
                        t.img_moving = True
                    elif mm <= M_LO:
                        t.img_moving = False                # hysteresis: in between keeps the last decision
                if C.OPTS["cutin_park_latch"] and getattr(t, "park_n", 0) >= PARK_N:
                    t.img_moving = False                # R8-3: seen parked >= 0.5 s inside 24 m -> stays parked
                if C.OPTS["side_scale"] and t.Z > PARK_Z and len(getattr(t, "Sh", ())) >= SCALE_N:
                    ts, ls, vs = (np.array(q) for q in zip(*t.Sh))
                    dtm = ts[None, :] - ts[:, None]
                    m = dtm >= 0.5
                    if m.any():                         # Theil-Sen d ln(w)/dt; closing = Z * rate; own = ego - closing
                        rate = float(np.median((ls[None, :] - ls[:, None])[m] / dtm[m]))
                        t.v_scale = float(np.mean(vs)) - t.Z * rate
                        if t.v_scale > V_SCALE_MOVING:
                            t.img_moving = True         # motion not visible beyond ~24 m; its scale change is
                t.static = t.confirmed and t.img_moving is False
                t.moving = t.confirmed and t.img_moving is True
            else:
                t.static = t.confirmed and vo is not None and vo <= V_SIDE_MOVING
                t.moving = t.confirmed and vo is not None and vo > V_SIDE_MOVING
            if len(t.Yh) >= 12:
                ts, ys = np.array([q[0] for q in t.Yh]), np.array([q[1] for q in t.Yh])
                dtm = ts[None, :] - ts[:, None]
                m = dtm >= 0.25
                t.dY = float(np.median((ys[None, :] - ys[:, None])[m] / dtm[m])) if m.any() else 0.0
            Y = float(np.median([q[1] for q in list(t.Yh)[-5:]])) if t.Yh else 0.0
            toward = Y * t.dY < 0
            inner = abs(Y) - C.CAR_W_PRIOR                    # inner edge = outer corner - car width prior
            t_enter = (inner - C.CORRIDOR_HALF) / abs(t.dY) if toward and abs(t.dY) >= DY_CUTIN else float("inf")
            t.cut_n = t.cut_n + 1 if (t.confirmed and t.moving and t.misses <= 1 and t_enter <= T_CUTIN) else 0
            if t.cut_n >= CUT_N:                               # consecutive matched frames
                t.cut = True
            elif t.cut and t.misses > 0 and t.Z < CUT_COAST_Z and t.misses <= 40:
                pass                                           # lost near the blind zone while cutting in: coast, keep target
            elif t.cut and not (t.misses <= 5 and toward and abs(t.dY) >= DY_CUTIN / 2):
                t.cut = False                                  # stopped moving in / moving back out / lost
            if t.cut and (best is None or t.Z < best.Z):
                best = t
        self.cutin = best
        def explained(oc):
            Yc = C.CX - (oc["box"][0] + oc["box"][2] / 2)          # side sign only
            for t in self.side.tracks:
                if t.misses > 10 or not t.Yh or (t.Yh[-1][1] > 0) != (Yc > 0):
                    continue
                if oc["Z"] is None:
                    if t.moving and t.Z < 10.0:
                        return True
                elif t.moving and t.Z - 3.0 < oc["Z"] < t.Z + 7.5:      # rear face .. side face (4.5 m car) + 3 m gate
                    return True
            return False
        out = [oc for oc in occ if not oc.get("inlane") and not explained(oc)]   # straddling blobs: side tracking only
        if self.occ_d is not None and self.occ_d >= 8.0 and not out and any(
            t.moving and t.misses <= 3 and self.occ_d < t.Z + 7.5 for t in self.side.tracks
        ):
            self.occ_d, self.occ_miss = None, 0      # R7-3b: the held occluder was moving traffic -> retract
            self.occ_hist.clear()
        return out

    def _in_cw_zone(self, t):
        """Crosswalk caution zone: along X from 1 m before to 5 m past the zebra (4 m deep), laterally the sidewalk
        side of the road up to 3.5 m beyond the corridor-side kerb distance used by the ROI (8.5 m)."""
        if not C.OPTS["cw_zone"] or self.cw_d is None:
            return False
        X = t.Z  # camera frame ~ bus front
        return self.cw_d - 1.0 <= X <= self.cw_d + 5.0 and abs(t.Y) <= 8.5

    def _near_clear(self, fs, center, y_h, z0=5.4, z1=8.0, frac=0.08):
        """R6: positive evidence that nothing stands right ahead: the ego-lane road between z0 and z1 m (just beyond the
        blind distance) is road-coloured (non-road pixel share < frac). A car within d0 covers these rows with its body."""
        if fs is None or center is None:
            return False
        shift = int(round(y_h - C.CY))
        r1 = int(ground_to_pixel(z0, float(np.polyval(center, z0)))[1]) + shift
        r0 = int(ground_to_pixel(z1, float(np.polyval(center, z1)))[1]) + shift
        lane = fs["lane"][r0:r1]
        if lane.sum() < 100:
            return False
        self.near_frac = float((fs["diff"][r0:r1] & lane).sum()) / float(lane.sum())
        return self.near_frac < frac

    def _ufld_step(self, img, center, conf):
        """R24 lane_model='ufld': on every ufld_every-th frame the UFLDv2 ego pair (both lines, width 2.5-4.2 m at X 8 m,
        centre within 2.5 m) replaces the fit; otherwise the existing fit is kept (fallback)."""
        if not hasattr(self, "_ufld"):
            from ..perception.ufld import UFLD
            self._ufld, self._ufld_n = UFLD(), -1
        self._ufld_n += 1
        if self._ufld_n % max(int(C.OPTS.get("ufld_every", 3)), 1):
            return center, conf
        from ..perception.ufld import ufld_gate
        c = ufld_gate(*self._ufld.fits(img))
        if c is None:
            return center, conf
        self.lane.center, self.lane.conf = c, 1.0
        return c, 1.0

    def _freespace(self, img, steer, v=0.0, dt=C.DT, center=None, conf=0.0):
        """R25 freespace_guard: road fraction of the bus corridor along the commanded arc (X 5-12 m). An EMA of
        'not road' switches to distrust (LANE / REACQ; R26 fs_hold: HOLD too; TURN drives on odometry). In distrust est is
        ignored: steer the most drivable arc and cap speed FS_V; no drivable arc -> stop. -> (steer, v cap or None).
        R26 options (CARLA_OPTS A/B, default off):
        - fs_source='color+yolop320': color decides; YOLOP is asked only when color is uncertain (0.30 <= frac < FS_UNC).
        - fs_recover: distrust latches FS_REC_HOLD_S after it clears, cap FS_REC_V; a guard stop (v < 0.3) longer than
          fs_stop_cap s sets self.fs_stuck (eval/carla_run counts it as not deliberate -> stuck abort) and escalates to a
          FS_ESC_V creep along the best arc if it has any road (>= FS_ESC_FRAC).
        R27 fs_lane (CARLA_OPTS A/B, default off; replaces the fs_recover behaviour while on):
        - fires after FS_LANE_N consecutive frames with color corridor < FS_LANE_TH (no EMA);
        - anchor: the last good est (LANE, conf >= ANCHOR_CONF, guard inactive) as a straight lane line in the slew
          odometry frame; dropped in TURN;
        - recovery steers the most drivable arc among arcs right of a seen yellow centre line and within ANCHOR_BAND of the
          anchor, cap FS_LANE_V; no such arc -> pursue the anchor line (or straight without one) at <= FS_REC_V;
          the guard never stops the bus (obstacles still do)."""
        from ..perception import freespace as FS
        o = C.OPTS
        lane_mode = bool(o.get("fs_lane"))
        if not hasattr(self, "_fs"):
            self._fs = FS.Consec(FS_LANE_N) if lane_mode else FS.Distrust()
            self.fs_stop_s, self.fs_stuck, self.fs_rec_t = 0.0, False, -1e9
            self._anchor, self._ap = FS.Anchor(), [0.0, 0.0]
        t = getattr(self, "t_run", 0.0)
        jst = getattr(getattr(self, "jn", None), "state", "LANE")
        states = ("LANE", "REACQ", "HOLD") if o.get("fs_hold") else ("LANE", "REACQ")
        fsrc = o.get("fs_source", "color")
        mc, my = FS.road_mask(img), None
        if fsrc in ("yolop320", "color+yolop320"):              # R25b: async YOLOP drivable mask (None when stale)
            if not hasattr(self, "_yolop"):
                from ..perception.yolop import YOLOP, AsyncMask
                self._yolop = AsyncMask(YOLOP())
            my = self._yolop.step(img, t)
            if my is not None:
                d10 = FS.d_right(my, 0.0, X=10.0)              # log only: no control effect
                nt = getattr(self, "nav_turn", None)           # not in junction states or near a turn hint
                adj = jst == "LANE" and (nt is None or float(nt["d_m"]) > junction.ENTER_M) and d10 is not None
                self.dbg_r25.update(fs_dr10=d10, fs_adj=int(adj and d10 >= FS.ADJ_M))
            self.dbg_r25["fs_src"] = 0 if my is None else (1 if fsrc == "yolop320" else 2)
        k = math.tan(steer) / C.WHEELBASE
        self.dbg_r25["fs_dr10c"] = FS.d_right(mc, 0.0, X=10.0)  # R28 log only: color d_R(10), straight ahead
        fc = FS.corridor(mc, k)
        fy = None if my is None else FS.corridor(my, k)
        if fsrc == "yolop320" and my is not None:
            m, frac, notroad, stop_frac = my, fy, fy < FS.FRAC_MIN["yolop"], FS.FRAC_MIN["yolop"]
        else:
            m, frac, stop_frac = mc, fc, FS.FRAC_MIN["color"] + 0.2
            notroad = fc < FS.FRAC_MIN["color"] or (fsrc == "color+yolop320" and fy is not None and fc < FS.FRAC_UNC
                                                    and fy < FS.FRAC_MIN["yolop"])
        on = self._fs.step(0.0 if notroad else 1.0, 0.5) if (jst in states and not lane_mode) else False
        if lane_mode:                                           # R27: consecutive frames below a lower threshold
            on = self._fs.step(0.0 if fc < FS_LANE_TH else (1.0 if fc >= FS_LANE_TH + 0.1 else 0.5)) if jst in states else False
        if jst not in states:
            self._fs.ema, self._fs.on = 0.0, False
            if lane_mode:
                self._fs.reset()
        if lane_mode:
            return self._fs_lane(img, mc, k, steer, v, dt, center, conf, on, jst, states, fc, fy, t)
        rec = bool(o.get("fs_recover"))
        if rec and on:
            self.fs_rec_t = t
        active = on or (rec and jst in states and t - self.fs_rec_t <= FS_REC_HOLD_S)
        self.dbg_r25.update(fs_frac=frac, fs_frac_c=fc, fs_frac_y=fy, fs_on=int(on), fs_dr=FS.d_right(m, k),
                            fs_rec=int(rec and active))
        cap = None
        if active:
            kb, fb = FS.best_arc(m, k)
            self.dbg_r25.update(fs_kb=kb, fs_fb=fb)
            steer, cap = math.atan(C.WHEELBASE * kb), (FS_REC_V if rec else FS_V)
            if fb < stop_frac:
                cap = 0.0
                if rec and getattr(self, "fs_esc", False) and fb >= FS_ESC_FRAC:   # escalation: creep along the best arc
                    cap = FS_ESC_V
        if rec:
            self.fs_stop_s = self.fs_stop_s + dt if cap is not None and cap <= FS_ESC_V and v < 0.3 else 0.0
            self.fs_stuck = self.fs_stop_s > float(o.get("fs_stop_cap", 8.0))
            self.fs_esc = active and (self.fs_stuck or getattr(self, "fs_esc", False))   # latched until the guard clears
            self.dbg_r25.update(fs_stop_s=round(self.fs_stop_s, 2), fs_stuck=int(self.fs_stuck), fs_esc=int(self.fs_esc))
        return steer, cap

    def _fs_lane(self, img, m, k, steer, v, dt, center, conf, on, jst, states, fc, fy, t):
        """R27 fs_lane recovery (see _freespace)."""
        from ..perception import freespace as FS
        from ..perception import centerline
        psi = getattr(self, "jpsi", 0.0)
        self._ap[0] += v * dt * math.cos(psi); self._ap[1] += v * dt * math.sin(psi)
        x, y, an = self._ap[0], self._ap[1], self._anchor
        if on:
            self.fs_rec_t = t
        active = on or (jst in states and t - self.fs_rec_t <= FS_REC_HOLD_S)
        lc = getattr(self, "lc", None)
        if jst == "TURN" or (lc is not None and lc.state != "IDLE") or (an.p0 is not None and t - an.t0 > ANCHOR_MAX_S):
            an.p0 = None                                        # dropped in a turn, a lane change, or when too old
        elif (not active and jst == "LANE" and center is not None and conf >= ANCHOR_CONF
              and abs(float(np.polyval(center, 0.0))) <= 2.5):
            an.set(x, y, psi, -float(np.polyval(center, 0.0)), math.atan(float(center[1])), self.odo)
            an.t0 = t
        e = dpsi = None
        if an.p0 is not None:
            e, dpsi = an.offset(x, y, psi)
        self.dbg_r25.update(fs_frac=fc, fs_frac_c=fc, fs_frac_y=fy, fs_on=int(on), fs_rec=int(active),
                            fs_anc=None if e is None else round(e, 3), fs_anc_age=None if an.p0 is None else round(self.odo - an.s0, 1))
        if not active:
            return steer, None
        yl = yellow_left(centerline.yellow_line(img))         # R28: a "yellow line" right of the bus is grass, not paint
        self.dbg_r25.update(fs_yel=None if yl is None else round(yl["y8"], 2))
        lr = getattr(self, "_lr", None)                        # R28: lat_ref=curb valid this frame -> curb target
        if lr is not None and lr.get("t") == t and lr.get("ec") is not None and lr.get("mask") is not None:
            best = FS.curb_arcs(lr["mask"], m, k, yl, lr["W"])
            if best is not None:
                self.dbg_r25.update(fs_kb=best[0], fs_fb=best[1], fs_mode=5)
                return math.atan(C.WHEELBASE * best[0]), FS_LANE_V
        best = FS.lane_arcs(m, k, yl, None)                    # R28: no straight anchor; best arc right of the yellow line
        if best is not None:
            self.dbg_r25.update(fs_kb=best[0], fs_fb=best[1], fs_mode=4)
            return math.atan(C.WHEELBASE * best[0]), FS_REC_V
        kb, fb = FS.best_arc(m, k)                             # R25 behaviour (this curve passed 3/3 in R25 fsy)
        self.dbg_r25.update(fs_kb=kb, fs_fb=fb, fs_mode=6)
        return math.atan(C.WHEELBASE * kb), FS_REC_V

    def _post_stop(self, v, dt):
        """R28b post_stop_cap: after standing still >= 1 s, cap PS_V until the bus has travelled post_stop_m (odometry,
        default 30 m) since departure. No perception input. -> v cap or None."""
        ps = getattr(self, "_ps", None)
        if ps is None:
            ps = self._ps = dict(still=0.0, on=False, dist=0.0)
        if v < 0.3:
            ps["still"] += dt
            if ps["still"] >= 1.0:
                ps.update(on=True, dist=0.0)
        else:
            ps["still"] = 0.0
            if ps["on"]:
                ps["dist"] += v * dt
                ps["on"] = ps["dist"] < float(C.OPTS.get("post_stop_m", 30.0))
        self.dbg_r25.update(ps_on=int(ps["on"]), ps_dist=round(ps["dist"], 1))
        return PS_V if ps["on"] else None

    def _vision_hint(self, v, prev_dbg, conf):
        """R33 nav_hints=False: perception/junction_detect.py declares an intersection from last frame's right road edge
        d_R(10) (YOLOP, curb or colour value, whichever ran) and this frame's lane-fit conf; nav/commands.py consumes the
        route label's next L/S/R on a detection inside its distance window -> (turn hint, lane-change hint). No label
        (self.nav unset, e.g. sim rows) -> no hints."""
        from ..perception.junction_detect import JunctionDetector
        if getattr(self, "_jd", None) is None:
            self._jd = JunctionDetector()
        d10 = next((prev_dbg.get(k) for k in ("fs_dr10", "lr_d10", "fs_dr10c") if prev_dbg.get(k) is not None), None)
        comp = None
        if C.OPTS.get("nh_lc_comp"):                           # R36 A/B (off): lane-frame cue during the bus's own lane change
            from ..perception.junction_detect import LcComp
            if getattr(self, "_lcc", None) is None:
                self._lcc = LcComp()
            lc = getattr(self, "lc", None)
            comp = self._lcc.step(None if lc is None else lc.state, 0.0 if lc is None else lc.shift(self.odo),
                                  getattr(self, "jpsi", None), getattr(getattr(self, "jn", None), "state", "LANE"))
        on, rise = self._jd.step(v, d10, conf, comp)
        if comp is not None:
            self.dbg_r25.update(nh_d10c=None if self._jd.d10c is None else round(self._jd.d10c, 2),
                                nh_dpsi=round(math.degrees(comp["dpsi"]), 1), nh_lat=round(comp["lat"], 2))
        q = getattr(self, "nav", None)
        if q is None:
            self.dbg_r25.update(nh_on=int(on), nh_rise=int(rise))
            return None, None
        turn, lc, dbg = q.step(self.odo, rise, on)
        self.dbg_r25.update(nh_on=int(on), nh_rise=int(rise), **dbg)
        return turn, lc

    def _lat_filter(self, img, center, conf, v, dt, jst):
        """R29 lat_filter (CARLA_OPTS A/B, off): perception/latfilter.py over [e, psi, W] in every junction state. Cues:
        this frame's lane fit est, YOLOP d_R(10) (shared with lat_ref when it runs), left yellow line. -> (center, steer
        override or None, v cap or None). In LANE/REACQ the fit offset is replaced by e (shape kept); when sd >
        LF_HOLD_SD the bus holds the filtered lane heading (psi -> 0) at <= LF_HOLD_V instead of chasing a lost est."""
        from ..perception import freespace as FS
        from ..perception.latfilter import LatFilter, v_cap
        t0 = time.perf_counter()
        r30 = bool(C.OPTS.get("lf_r31"))
        if not hasattr(self, "_lf"):
            self._lf, self._lf_jpsi = LatFilter(r31=r30), None
        t = getattr(self, "t_run", 0.0)
        lr = getattr(self, "_lr", None)
        if lr is not None and lr.get("t") == t:
            d10, y8 = lr["d10"], (lr.get("y8raw") if r30 else lr["y8"])
        else:
            if not hasattr(self, "_yolop"):
                from ..perception.yolop import YOLOP, AsyncMask
                self._yolop = AsyncMask(YOLOP())
            yolop_guard = C.OPTS.get("freespace_guard") and C.OPTS.get("fs_source") in ("yolop320", "color+yolop320")
            my = self._yolop.step_peek(t) if yolop_guard else self._yolop.step(img, t)
            d10 = None if my is None else FS.d_right(my, 0.0, X=10.0)
            yraw = centerline.yellow_line(img)
            yl = yraw if r30 else yellow_left(yraw)             # R30/R31: the association needs yellow right of the bus too
            y8 = None if yl is None else yl["y8"]
            self.dbg_r25["fs_dr10"] = d10
        if not C.OPTS.get("freespace_guard") and "fs_dr10c" not in self.dbg_r25:   # R29: color d_R(10) without the guard
            self.dbg_r25["fs_dr10c"] = FS.d_right(FS.road_mask(img), 0.0, X=10.0)
        jp = getattr(self, "jpsi", None)
        if jp is None:
            dpsi = v * math.tan(self.steer_prev) / C.WHEELBASE * dt
        else:
            dpsi = 0.0 if self._lf_jpsi is None else jp - self._lf_jpsi
            self._lf_jpsi = jp
        lc = getattr(self, "lc", None)
        js = "TURN" if (lc is not None and lc.state != "IDLE") else jst      # lane change: the lane frame moves too
        est = None if center is None else -float(np.polyval(center, 0.0))
        pw = getattr(self.lane, "pair_w", None) if hasattr(self, "lane") else None
        cnn = self._lat_head(img) if C.OPTS.get("lat_head", "off") == "cnn" else None   # R35 A/B (off)
        self._lf.lh_gate = float(C.OPTS.get("lat_head_gate", 0.0) or 0.0)                 # R36 A/B (0 = off)
        e, sd, psi, W, acc = self._lf.step(v, dpsi, dt, js, est, conf, d10, y8, pw, cnn=cnn) if r30 else \
            self._lf.step(v, dpsi, dt, js, est, conf, d10, y8, cnn=cnn)
        st = cap = None
        self.dbg_r25["lf_sb"] = None
        if e is not None and jst in ("LANE", "REACQ") and js != "TURN":
            self.dbg_r25["lf_sb"] = None if est is None else round(e - est, 3)   # R31: steer-back = filter e - fit est (m)
            if center is not None:                              # steer back toward the filtered offset (pure pursuit)
                center = np.array(center, float); center[-1] = -e
            else:
                center = np.array([0.0, 0.0, -e])
            if sd > (LF30_HOLD_SD if r30 else LF_HOLD_SD):      # R30: hold only when really lost
                st, cap = -LF_K_PSI * psi, LF_HOLD_V
            elif r30 and sd >= 1.0:
                cap = LF30_MID_V
        vc = v_cap(sd, sd_lo=1.0, sd_hi=2.0) if r30 else v_cap(sd)
        if r30 and jst not in ("LANE", "REACQ"):                # R31: HOLD/TURN: the filter neither steers nor caps
            vc = None
        cap = vc if cap is None else (cap if vc is None else min(cap, vc))
        if r30:
            lf = self._lf
            rn = [None if n is None else round(n, 2) for n in lf.nis]
            self.dbg_r25.update(lf_nis_e=rn[0], lf_nis_d=rn[1], lf_nis_y=rn[2], lf_assoc=lf.code,
                                lf_yoff=lf.yoff, lf_pw=None if pw is None else round(pw, 2),
                                lf_wchk=None if pw is None else int(2.8 <= pw <= 4.2),
                                lf_yside=None if y8 is None else (1 if y8 >= 0 else -1))
        self.dbg_r25.update(lf_e=None if e is None else round(e, 3), lf_sd=None if sd is None else round(sd, 3),
                            lf_psi=None if psi is None else round(psi, 4), lf_W=None if W is None else round(W, 3),
                            lf_acc=acc, lf_lhg=getattr(self._lf, "lhg", 0), lf_hold=int(st is not None), lf_ms=round((time.perf_counter() - t0) * 1e3, 3))
        return center, st, cap

    def _wp_head_step(self, img, v, dt, prev_dbg, conf):
        """M5/M6 (CARLA_OPTS wp_head='shadow'|'active', CARLA 미검증): command-conditioned waypoint head -> steer."""
        mode = C.OPTS.get("wp_head", "off")
        if mode not in ("shadow", "active"):
            return None
        if getattr(self, "_wp", None) is None:
            from ..perception.wphead import WPHeadONNX
            self._wp = WPHeadONNX(C.OPTS.get("wp_head_model"), int(C.OPTS.get("wp_head_threads", 2)))
            self._wp_k, self._wp_last, self._wp_tstop = 0, None, 0.0
        if v < 0.3:
            self._wp_tstop = min(30.0, self._wp_tstop + dt)
        else:
            self._wp_tstop = 0.0
        cmd = "S"
        wp_nav = getattr(self, "wp_nav", None)
        if wp_nav is not None:
            from ..perception.junction_detect import JunctionDetector
            if getattr(self, "_jd", None) is None:
                self._jd = JunctionDetector()
            d10 = next((prev_dbg.get(k) for k in ("fs_dr10", "lr_d10", "fs_dr10c") if prev_dbg.get(k) is not None), None)
            if d10 is None:
                from ..perception import freespace as FS
                d10 = FS.d_right(FS.road_mask(img), 0.0, X=10.0)
                self.dbg_r25["fs_dr10c"] = d10
            on, _ = self._jd.step(v, d10, conf, None)
            self.dbg_r25["nh_on"] = int(on)
            cmd = wp_nav.step(on, dt=dt, turning=(abs(self.steer_prev) > 0.08), v=v, odo=self.odo,
                              steer=self.steer_prev, wheelbase=C.WHEELBASE)
        else:
            nt = getattr(self, "nav_turn", None)
            if isinstance(nt, dict) and nt.get("kind"):
                cmd = nt["kind"][0].upper()
            elif getattr(self, "nav", None) is not None and getattr(self.nav, "active", None) is not None:
                cmd = self.nav.active["kind"][0].upper()
        k = self._wp_k; self._wp_k += 1
        every = max(1, int(C.OPTS.get("wp_head_every", 2)))
        if self._wp_last is None or k % every == 0:
            from ..perception.wphead import wp_pure_pursuit
            out = self._wp(img, v, cmd=cmd, t_stop=self._wp_tstop)
            wp_st = wp_pure_pursuit(out["mu"], v)
            self._wp_last = dict(steer=wp_st, mu=out["mu"], b=out["b"], lat=out.get("lat"), ms=out["ms"], cmd=cmd)
            mu2, b2 = out["mu"][3], out["b"][3]
            self.dbg_r25.update(wp_mode=mode, wp_cmd=cmd, wp_steer=round(wp_st, 4),
                                wp_x2s=round(float(mu2[0]), 2), wp_y2s=round(float(mu2[1]), 2),
                                wp_b2s=round(float(b2[1]), 3), wp_ms=round(out["ms"], 2))
            if out.get("lat") is not None:
                lt = out["lat"]
                self.dbg_r25.update(lh_e=round(lt["e"], 3), lh_sd=round(lt["sd_e"], 3),
                                    lh_psi=round(lt["psi"], 4), lh_W=round(lt["W"], 3), lh_ms=0.0)
        else:
            self.dbg_r25.update(wp_mode=mode, wp_cmd=cmd, wp_steer=round(self._wp_last["steer"], 4))
        return self._wp_last["steer"]

    def _lat_head(self, img):
        """R35 lat_head=cnn (CARLA_OPTS A/B, off; with lat_filter): learned camera-only head (perception/lathead.py, ONNX
        Runtime CPU) every lat_head_every frames -> measurement dict for the lat_filter, with its own R floors."""
        if getattr(self, "_lh", None) is None:
            from ..perception.lathead import LatHead, model_for
            path = C.OPTS.get("lat_head_model") or model_for(C.OPTS.get("lat_head_arch", "tiny"))   # R36: tiny by default
            self._lh, self._lh_k, self._lh_last = LatHead(path, int(C.OPTS.get("lat_head_threads", 1))), 0, None
        k = self._lh_k; self._lh_k += 1
        if k % max(1, int(C.OPTS.get("lat_head_every", 1))) == 0:
            o = self._lh(img)
            o.update(r_e=float(C.OPTS.get("lat_head_r", 0.3)), r_psi=float(C.OPTS.get("lat_head_r_psi", 0.03)))
            self._lh_last = o
            self.dbg_r25.update(lh_e=round(o["e"], 3), lh_sd=round(o["sd_e"], 3), lh_psi=round(o["psi"], 4),
                                lh_W=round(o["W"], 3), lh_ms=round(self._lh.ms, 2))
            return o
        return None                                             # skipped frame: no measurement (no stale reuse)

    def _lat_ref(self, img, center, conf):
        """R28-prep lat_ref='curb' (CARLA_OPTS A/B, off): when the fit and the right road boundary disagree for N frames
        (perception/curbref.py), steer on the boundary: the fit is shifted so its offset is e_curb (shape kept), or a
        straight line at e_curb when there is no fit. Needs the async YOLOP drivable mask (stale -> no change)."""
        from ..perception import freespace as FS, centerline
        from ..perception.curbref import CurbRef
        if not hasattr(self, "_curb"):
            self._curb = CurbRef(n=int(C.OPTS.get("lat_ref_n", 5)))
        if not hasattr(self, "_yolop"):
            from ..perception.yolop import YOLOP, AsyncMask
            self._yolop = AsyncMask(YOLOP())
        t = getattr(self, "t_run", 0.0)
        my = self._yolop.step(img, t) if C.OPTS.get("fs_source") not in ("yolop320", "color+yolop320") or \
            not C.OPTS.get("freespace_guard") else self._yolop.step_peek(t)
        d10 = None if my is None else FS.d_right(my, 0.0, X=10.0)
        yraw = centerline.yellow_line(img)
        yl = yellow_left(yraw)
        nt = getattr(self, "nav_turn", None)
        jst = getattr(getattr(self, "jn", None), "state", "LANE")
        est = None if center is None else -float(np.polyval(center, 0.0))
        ref, on, ec = self._curb.step(jst, est, conf, d10, None if nt is None else float(nt["d_m"]),
                                      None if yl is None else yl["y8"])
        self._lr = dict(t=t, ec=ec, est=est, mask=my, W=self._curb.W, d10=d10, y8=None if yl is None else yl["y8"],
                        y8raw=None if yraw is None else yraw["y8"])
        self.dbg_r25["fs_dr10"] = d10                          # R29: YOLOP d_R(10) column (empty in all R28 runs)
        self.dbg_r25.update(lr_on=int(on), lr_ec=ec, lr_d10=d10, lr_W=round(self._curb.W, 3),
                            lr_yel=None if yl is None else round(yl["y8"], 2))
        if not on or ref is None:
            return center
        if center is None:
            return np.array([0.0, 0.0, -ref])
        c = np.array(center, dtype=float)
        c[2] = -ref
        return c

    def step(self, img, v, dt=C.DT, side=None):
        s2_diag_enabled = bool(getattr(self, "_s2_diag_enabled", False))
        s2_guard_enabled = bool(getattr(self, "_s2_yield_guard_enabled", False))
        if not s2_guard_enabled:
            self._s2_yield_guard.reset()
            if self._s2_yield_guard_prev_enabled:
                for track in self.peds.tracks:
                    if hasattr(track, "_s2_yield_guard_track_key"):
                        delattr(track, "_s2_yield_guard_track_key")
                self._s2_yield_guard_next_track_key = 1
        self._s2_yield_guard_prev_enabled = s2_guard_enabled
        s2_guard_was_active = bool(s2_guard_enabled and self._s2_yield_guard.active)
        s2_guard_raw_hits = []
        s2_guard_brake_applied = False
        s2_guard_state = None
        s2_guard_brake_range = None
        guard_for_control = False
        if s2_diag_enabled:
            try:
                self._s2_diag_risk = {}
                self._s2_diag_latches = {}
                self._s2_diag_error = None
            except Exception as exc:
                self._s2_diag_enabled = False
                s2_diag_enabled = False
                self._s2_diag_error = f"{type(exc).__name__}: {exc}"
        tk = [time.perf_counter()]
        nt = getattr(self, "nav_turn", None)                     # R22: asphalt gate only on a plain road, not at junctions
        jn = getattr(self, "jn", None)
        self.lane.asphalt_ok = (jn is None or jn.state == "LANE") and (nt is None or float(nt["d_m"]) > junction.ENTER_M)
        center, conf, bev = self.lane.detect(img, [t.box for t in self.tracker.tracks if t.confirmed])
        o = C.OPTS
        self._frame, self._yolo_dets = (img, center, C.CY), None
        ev = int(o.get("det_every", 1) or 1)                   # HYBRID2: YOLO every ev-th frame, raw boxes re-used between
        self._det_k = getattr(self, "_det_k", -1) + 1
        self.det_reused = bool(ev > 1 and o["det_backend"] in ("yolo", "yolo11n") and self._det_k % ev != 0
                               and dl_detector.reuse_last(img))
        prev_dbg, self.dbg_r25 = getattr(self, "dbg_r25", {}), {}
        if not o.get("nav_hints", True):                       # R33: junctions from the camera + the route label's commands
            self.nav_turn, self.nav_lc = self._vision_hint(v, prev_dbg, conf)   # (no route geometry, no map)
        if o.get("lane_model") == "ufld":                      # R24 (CARLA_OPTS, off): UFLDv2 replaces the fit every
            center, conf = self._ufld_step(img, center, conf)   #   ufld_every frames when it finds a plausible pair
        elif o.get("lane_model") == "fit_ufld_veto":           # R24b (CARLA_OPTS A/B, off): UFLD only on a suspect fit
            if not hasattr(self, "_veto"):
                from ..perception.ufld import UFLD, Veto
                self._veto = Veto(UFLD())
            center, conf = self._veto.step(img, center, conf, self.lane.pair_w, getattr(self, "t_run", 0.0))
            self.lane.center, self.lane.conf = center, conf
            vt = self._veto
            self.ufld_ms = vt.ms[-1] if vt.ms else None        # R25: last finished (background) UFLD call
            self.dbg_r25.update(veto_trig=vt.n_trig, veto_run=vt.n_run, veto_used=vt.n_used, veto_agree=vt.n_agree)
        if o.get("lat_odo_gate"):                              # R20/R21: filter jumps only; never invent a measurement
            if not hasattr(self, "_lat_gate"):
                self._lat_gate = LatOdoGate()
            jst = getattr(getattr(self, "jn", None), "state", "LANE")
            if jst in ("HOLD", "TURN", "REACQ"):               # off and reset in a junction, and on the first LANE
                self._lat_gate.reset()                         #   frame after a turn (previous state is still TURN/REACQ)
            else:
                center, conf = self._lat_gate.step(center, conf, v, self.steer_prev, dt)
                self.lane.center, self.lane.conf = center, conf
        tk.append(time.perf_counter())
        y_h = self.lane.y_h if o["online_yh"] else C.CY
        self.odo += v * dt
        self.t_run = getattr(self, "t_run", 0.0) + dt
        if o["ped_ytrend"] or o["ped_static"] or o["occ_bear"]:   # R8-8b: dead-reckoned ego pose (rear axle x, y, heading) from speed + steering command
            ex, ey, ep = getattr(self, "pose", (0.0, 0.0, 0.0))
            self.pose = (ex + v * math.cos(ep) * dt, ey + v * math.sin(ep) * dt, ep + v * math.tan(self.steer_prev) / C.WHEELBASE * dt)
        st_odo = self.steer_prev
        if o.get("odo_delay"):          # R13 experiment: odometry with the actuator delay (N frames) instead of the command
            self.st_hist = getattr(self, "st_hist", [0.0] * 8)
            st_odo = self.st_hist[-1 - int(o["odo_delay"])]
        res = self.gm.update(img, v, st_odo, dt)[0] if o["mc"] else None
        if o["mc"]:                     # R8-17: absolute pitch from the mc relative pitch (oscillator Kalman); used only with pitch_kf
            self.pitch_est = self.pkf.step(self.gm.rel, self.gm.tau)
            if o["pitch_kf"]:
                y_h = C.CY - C.F * math.tan(self.pitch_est)
        tk.append(time.perf_counter())
        if o.get("lane_change"):                                # R14-5: nav lane-change hint -> shifted lane-centre target
            if not hasattr(self, "lc"):
                self.lc = lane_change.LaneChange()
            center, lc_reset = self.lc.update(getattr(self, "nav_lc", None), center, v, self.odo,
                                              hold=hasattr(self, "jn") and self.jn.state in ("TURN", "REACQ"))
            if lc_reset:                                        # search both bands afresh around the bus (new lane)
                self.lane.fits, self.lane.hold_conf, self.lane.center = [None, None], [0.0, 0.0], None
        jkap = jv = None
        if o.get("junction"):                                   # R14: junction = nav turn hint + dead-reckoned heading
            if not hasattr(self, "jn"):
                self.jn, self.jpsi = junction.Junction(), 0.0
            self.jn.chain_path = bool(o.get("chain_path"))     # R22
            st = self.steer_prev
            slew = float(o.get("odo_steer_slew", 0.0))         # R24: the wheel follows the command at most slew rad/s
            if slew > 0:                                       #   (CARLA steering lag; offline leave-one-out, R15.md 13)
                self.odo_st = st = slew_step(getattr(self, "odo_st", st), st, slew, dt)
            self.jpsi += float(o.get("odo_yaw_gain", 1.0)) * v * math.tan(st) / C.WHEELBASE * dt
            jkap, jv = self.jn.update(getattr(self, "nav_turn", None), center, conf, self.jpsi, self.odo,
                                      lc=hasattr(self, "lc") and self.lc.state != "IDLE",
                                      lc_dpsi=self.lc.heading_offset(self.odo) if hasattr(self, "lc") else 0.0,
                                      pair_w=getattr(self.lane, "pair_w", None), check_w=bool(o.get("post_turn_w")))
            hm = o.get("hold_right_m")
            if hm and jkap is not None and self.jn.state == "HOLD":
                jkap += self._hold_right(float(hm))
            raw_center = center
            if jkap is not None:                                # the lane fit (curb / sidewalk edges) is not used here;
                center = junction.path_center(jkap)             # perception ROIs follow the driven arc instead
                if not junction.lane_valid(self.lane.center, conf):   # drop the tracked priors: the next frame searches
                    self.lane.fits, self.lane.hold_conf, self.lane.center = [None, None], [0.0, 0.0], None   # both bands afresh
        if o.get("yellow_rule") and o.get("junction") and hasattr(self, "jn"):
            center, yv = self._yellow_rule(img, raw_center if jkap is not None else center, jkap, center)
            if yv is not None:                                  # R16: the rule also overrides a junction HOLD / REACQ
                self.yel_v, jkap = yv, None                     #   heading hold and corrects its held heading
        fit_center = raw_center if jkap is not None else center
        if o.get("lat_ref") == "curb":
            center_lr = self._lat_ref(img, center, conf)        # R28-prep (A/B): curb lateral reference on a poisoned fit
            center = center if o.get("lat_filter") else center_lr   # R29: the filter replaces the curb switch
        lf_st = lf_v = None
        if fit_center is not None:                              # R30: raw fit est (est_lat_m is the steered centre)
            self.dbg_r25["est_fit"] = round(-float(np.polyval(fit_center, 0.0)), 3)
        if o.get("lat_filter"):                                 # R29 (A/B): always-on lateral Kalman filter
            jst = getattr(getattr(self, "jn", None), "state", "LANE")
            c_lf, lf_st, lf_v = self._lat_filter(img, fit_center, conf, v, dt, jst)
            if jkap is None:
                center = c_lf
        if o.get("lane_mem"):                                   # R11 experimental (default OFF): rear-axle pursuit on remembered lane
            if not hasattr(self, "lmem"):
                self.lmem = pure_pursuit.LaneMemory(ld_min=float(o.get("lane_mem_ld_min", 11.0)))   # R12: Ld >= 11 m, near end 8 m,
                                                                 # glitch guard; R14: CARLA_OPTS lane_mem_ld_min 10.5
                self.lmem.OUT_TAU = float(o.get("lane_mem_tau", self.lmem.OUT_TAU))
            self.lmem.PAIR_GATE = bool(o.get("lane_jump_w"))      # R17
            pw = getattr(self.lane, "pair_w", None)
            self.lmem.update(center if jkap is None else None, v, self.steer_prev, dt,
                             pair_ok=pw is not None and junction.PAIR_W[0] <= pw <= junction.PAIR_W[1])
            steer = self.lmem.steer(center, v, dt)
        else:
            steer = pure_pursuit.steer(center, v) if center is not None else 0.0
        if jkap is not None:
            steer = math.atan(C.WHEELBASE * jkap)
        elif lf_st is not None:
            steer = lf_st                                       # R29: lost -> hold the filtered lane heading
        wp_st = self._wp_head_step(img, v, dt, prev_dbg, conf)
        cand_wp_yel = None
        cand_wp_prelc = None
        if wp_st is not None and o.get("wp_head") == "active":
            wp_nav_ref = getattr(self, "wp_nav", None)
            if wp_nav_ref is not None:
                tr_now = int(getattr(wp_nav_ref, "transitions", 0))
                leg_now = int(getattr(wp_nav_ref, "leg", 0))
                if tr_now != getattr(self, "_wp_prev_tr", tr_now) or leg_now != getattr(self, "_wp_prev_leg", leg_now):
                    self._wp_yel_wide_odo = -1e9
                self._wp_prev_tr, self._wp_prev_leg = tr_now, leg_now
            in_jx = bool(self.dbg_r25.get("nh_on"))
            if in_jx:
                if getattr(self, "_wp_jx_odo0", None) is None:
                    self._wp_jx_odo0 = self.odo
            else:
                self._wp_jx_odo0 = None
            wp_in_turn = bool(getattr(getattr(self, "wp_nav", None), "_in_jx", False))
            yl = None
            straight_yel = False
            if o.get("wp_yellow_guard") or o.get("wp_preturn_lc"):
                yl = centerline.yellow_line(img)
                self.dbg_r25["wp_y8"] = None if yl is None else round(yl["y8"], 2)
                conc = 0.0 if yl is None else (yl["n"] / max(yl.get("total", yl["n"]), 1))
                straight_yel = (yl is not None and abs(yl["slope"]) < 0.22
                                and (conc >= 0.55 or (conc >= 0.30 and yl["n"] >= 300 and yl["y8"] > 0.0)))
                if o.get("wp_yellow_guard") and (not in_jx) and straight_yel and yl["y8"] > -2.5:
                    self._wp_yel_odo = self.odo
                    if yl["y8"] < 2.35:
                        self._wp_yel_near_odo = self.odo
                    if yl["y8"] > 2.8:
                        self._wp_yel_wide_odo = self.odo
            yel_recent = (self._wp_jx_odo0 is not None
                          and (self._wp_jx_odo0 - getattr(self, "_wp_yel_odo", -1e9)) < 15.0)
            yel_wide = (self._wp_jx_odo0 is not None
                        and (self._wp_jx_odo0 - getattr(self, "_wp_yel_wide_odo", -1e9)) < 70.0)
            entry_m = 14.5 if yel_wide else 10.0
            hold_jx_l = (in_jx and self.dbg_r25.get("wp_cmd") == "L"
                         and yel_recent and (self.odo - self._wp_jx_odo0) < entry_m)
            # Only block left-turn cut-in when yellow centreline is immediately on our left (inner lane);
            # on multi-lane roads (y8 >= 2.35 m), allow wp_head to smoothly shift into the inner lane!
            yel_near_now = (straight_yel and yl is not None and -2.5 < yl["y8"] < 2.35) or (
                (not straight_yel) and (self.odo - getattr(self, "_wp_yel_near_odo", -1e9)) < 18.0
            )
            hold_yel_l = ((not in_jx) and (not wp_in_turn) and self.dbg_r25.get("wp_cmd") == "L" and yel_near_now)
            hold_left_straight = hold_jx_l or hold_yel_l
            if hold_yel_l:
                wp_st = min(wp_st, 0.0)
            elif hold_jx_l:
                wp_st = min(wp_st, 0.03)
            if wp_nav_ref is not None and getattr(wp_nav_ref, "_in_jx", False):
                td = float(getattr(wp_nav_ref, "_turn_deg", 0.0))
                wcmd = self.dbg_r25.get("wp_cmd")
                if wcmd == "R" and -71.0 < td <= -35.0:
                    wp_st = min(wp_st, -0.055)
                elif wcmd == "L" and 35.0 <= td < 71.0:
                    wp_st = max(wp_st, 0.055)
            yel_wide_turn = (self.odo - getattr(self, "_wp_yel_wide_odo", -1e9)) < 100.0
            if self.dbg_r25.get("wp_cmd") == "L" and (in_jx or wp_in_turn) and yel_wide_turn and not hold_left_straight:
                wp_st = min(wp_st, 0.29)
            assist = 0.0
            if (
                o.get("wp_lat_assist")
                and (not in_jx)
                and (not wp_in_turn)
                and abs(wp_st) < 0.08
                and abs(self.steer_prev) < 0.08
            ):
                wp_lat = (getattr(self, "_wp_last", None) or {}).get("lat")
                lh = wp_lat if wp_lat is not None else (self._lat_head(img) or getattr(self, "_lh_last", None))
                if (
                    lh is not None
                    and 0.35 < abs(lh["e"]) < 1.50
                    and abs(lh["psi"]) < 0.20
                    and lh["sd_e"] < 0.65
                ):
                    assist = float(np.clip(-0.09 * lh["e"] - 0.22 * lh["psi"], -0.09, 0.09))
            else:
                self._lh_last = None
            if hold_left_straight and assist > 0.0:
                assist = 0.0
            yel_bias = 0.0
            lc_bias = 0.0
            occ_nudge = 0.0
            if o.get("wp_yellow_guard") or o.get("wp_preturn_lc"):
                if o.get("wp_yellow_guard") and (not in_jx) and straight_yel and yl["y8"] > -2.5:
                    if yl["y8"] < 1.85 and wp_st > 0.0:
                        wp_st = 0.0
                    self._wp_yel_n = getattr(self, "_wp_yel_n", 0) + 1 if yl["y8"] < 1.65 else 0
                    if yl["y8"] < 1.82:
                        yel_bias = float(np.clip(-0.18 * (1.82 - yl["y8"]) + 0.35 * min(0.0, yl["slope"]), -0.26, 0.0))
                        if self._wp_yel_n >= 2 and yl["y8"] < 1.35:
                            yel_bias = min(yel_bias, float(np.clip(-0.15 - 0.07 * (1.35 - yl["y8"]), -0.26, -0.15)))
                            cand_wp_yel = 4.5
                        self._wp_prelc = False
                else:
                    self._wp_yel_n = 0
                wp_cmd_now = self.dbg_r25.get("wp_cmd")
                strict_yel = straight_yel and abs(yl["slope"]) < 0.15
                if (
                    o.get("wp_preturn_lc")
                    and wp_cmd_now == "L"
                    and v > 2.5
                    and abs(wp_st) < 0.12
                    and abs(self.steer_prev) < 0.08
                    and self._wp_yel_n == 0
                    and yl is not None
                    and yl["y8"] > 2.35
                    and ((not in_jx) or strict_yel)
                ):
                    pre_trig = strict_yel and yl["y8"] > 2.9
                    self._wp_prelc_n = getattr(self, "_wp_prelc_n", 0) + 1 if pre_trig else 0
                    if self._wp_prelc_n >= 2:
                        self._wp_prelc = True
                    if getattr(self, "_wp_prelc", False):
                        lc_bias = float(np.clip(0.05 * (yl["y8"] - 2.10) + 0.45 * yl["slope"], 0.0, 0.085))
                        if lc_bias > 0.0:
                            assist = 0.0
                            cand_wp_prelc = 6.0
                else:
                    self._wp_prelc_n = 0
                    if wp_cmd_now != "L" or v < 1.5 or (yl is not None and yl["y8"] <= 2.35) or (in_jx and not strict_yel):
                        self._wp_prelc = False
            else:
                self._wp_yel_n = 0
                self._wp_prelc_n = 0
                if in_jx or v < 1.5 or self.dbg_r25.get("wp_cmd") != "L":
                    self._wp_prelc = False
            # Vision-only closed-loop lateral clearance around encroaching right-curb parked vehicles (e.g. S3 van)
            # Never swerve left when a right turn (R) is queued or when object is far away
            occ_yin = getattr(self, "occ_yin", None)
            if (
                self.occ_d is not None and -1.5 <= self.occ_d <= 15.0
                and occ_yin is not None and -1.95 < occ_yin < -0.50
                and not in_jx and not wp_in_turn and v > 0.8
                and self.dbg_r25.get("wp_cmd") != "R"
                and (yl is None or yl["y8"] > 1.35)
            ):
                gap_need = max(0.0, 2.00 + occ_yin)
                occ_nudge = float(np.clip(0.10 * gap_need, 0.02, 0.075))
                if wp_st < 0.0:
                    wp_st = 0.0
                if assist < 0.0:
                    assist = 0.0
            self.dbg_r25["wp_assist"] = round(assist, 4)
            self.dbg_r25["wp_yel_bias"] = round(yel_bias, 4)
            self.dbg_r25["wp_prelc"] = round(lc_bias, 4)
            if o.get("fsd_smooth"):
                if v < 0.20:
                    # Hold gentle steering at standstill instead of snapping to 0.0 (eliminates curve restart stutter)
                    target_st = float(self.steer_prev * 0.90) if abs(self.steer_prev) > 0.04 else 0.0
                else:
                    target_st = float(np.clip(wp_st + assist + yel_bias + lc_bias + occ_nudge, -0.46, 0.40))
                steer = slew_step(self.steer_prev, target_st, 1.05, dt)
            else:
                if v < 0.4:
                    target_st = 0.0
                else:
                    target_st = float(np.clip(wp_st + assist + yel_bias + lc_bias + occ_nudge, -0.46, 0.40))
                steer = slew_step(self.steer_prev, target_st, 1.05, dt)
        cand = {"cruise": self.cruise}
        if o.get("wp_head") == "active":
            kap_wp = abs(math.tan(steer)) / C.WHEELBASE
            if o.get("fsd_smooth"):
                # Asymmetric EMA curvature profile: prepares promptly for 90-deg turns, glides briskly through gentle bends
                wp_last = getattr(self, "_wp_last", None)
                kap_prev = 0.0
                if wp_last is not None and wp_last.get("mu") is not None:
                    pts_p = wp_last["mu"]
                    for xk, yk in pts_p[2:]:
                        if xk > 3.0 and math.isfinite(xk) and math.isfinite(yk):
                            kap_prev = max(kap_prev, abs(2.0 * float(yk)) / max(float(xk) * float(xk) + float(yk) * float(yk), 9.0))
                kap_raw = max(kap_wp, 0.85 * kap_prev)
                prev_k = getattr(self, "_kap_ema", kap_raw)
                alpha_k = 0.55 if kap_raw > prev_k else 0.16
                self._kap_ema = (1.0 - alpha_k) * prev_k + alpha_k * kap_raw
                if self._kap_ema > 0.014:
                    # Smooth physics curve: gentle bends 21-29 km/h, tight 90-deg apexes 15.0-16.5 km/h (tight lane tracking)
                    v_c = math.sqrt(1.65 / self._kap_ema)
                    cand["wp_curve"] = float(np.clip(v_c, 4.15, self.cruise))
                if kap_prev > 0.025:
                    cand["wp_curve"] = min(cand.get("wp_curve", self.cruise), max(4.15, math.sqrt(1.22 / kap_prev)))
                if abs(steer) > 0.24:
                    cand["wp_curve"] = min(cand.get("wp_curve", self.cruise), 4.15)
                if cand_wp_yel is not None:
                    cand["wp_yellow"] = max(cand_wp_yel, 4.8)
                if cand_wp_prelc is not None:
                    cand["wp_prelc"] = cand_wp_prelc
                if bool(self.dbg_r25.get("nh_on")) and self.dbg_r25.get("wp_cmd") in ("L", "R"):
                    cand["wp_jx_turn"] = 4.85
            else:
                if abs(steer) > 0.22:
                    cand["wp_curve"] = min(max(3.2, math.sqrt(0.95 / max(kap_wp, 1e-4))), 3.8)
                elif abs(steer) > 0.14:
                    cand["wp_curve"] = min(max(3.6, math.sqrt(1.05 / max(kap_wp, 1e-4))), 4.8)
                elif kap_wp > 0.015:
                    cand["wp_curve"] = max(4.0, math.sqrt(A_LAT / kap_wp))
                if cand_wp_yel is not None:
                    cand["wp_yellow"] = cand_wp_yel
                if cand_wp_prelc is not None:
                    cand["wp_prelc"] = cand_wp_prelc
                wp_last = getattr(self, "_wp_last", None)
                if wp_last is not None and wp_last.get("mu") is not None:
                    pts_p = wp_last["mu"]
                    kap_prev = 0.0
                    for xk, yk in pts_p[2:]:
                        if xk > 3.0 and math.isfinite(xk) and math.isfinite(yk):
                            kap_prev = max(kap_prev, abs(2.0 * float(yk)) / max(float(xk) * float(xk) + float(yk) * float(yk), 9.0))
                    if kap_prev > 0.022:
                        cand["wp_preview"] = max(3.6, math.sqrt(1.05 / kap_prev))
                if bool(self.dbg_r25.get("nh_on")) and self.dbg_r25.get("wp_cmd") in ("L", "R"):
                    cand["wp_jx_turn"] = 4.8
        if lf_v is not None:
            cand["lat_filter"] = lf_v
        if self.lane.center is not None:                       # R25 logging: lane heading / curvature vs odometry
            c = self.lane.center
            self.dbg_r25.update(th_lane=math.degrees(math.atan(float(np.polyval(np.polyder(c), 10.0)))),
                                k_fit=2.0 * float(c[0]))
        self.dbg_r25["k_odom"] = math.tan(getattr(self, "odo_st", self.steer_prev)) / C.WHEELBASE
        if o.get("freespace_guard"):                           # R25 (CARLA_OPTS A/B): est-independent road check
            steer, fs_v = self._freespace(img, steer, v, dt, center, conf)
            if fs_v is not None:
                cand["freespace"] = fs_v
        if o.get("post_stop_cap"):                             # R28 (A/B): no 7-8 m/s on the bend after a stop
            pv = self._post_stop(v, dt)
            if pv is not None:
                cand["post_stop"] = pv
        if o.get("wp_head") != "active":
            if jv is not None:
                cand["junction"] = jv
            if getattr(self, "yel_v", None) is not None:
                cand["yellow"] = self.yel_v
        if o.get("wp_head") != "active":
            if center is not None and abs(2 * center[0]) > 1e-4:
                cand["curve"] = math.sqrt(A_LAT / abs(2 * center[0]))
            if conf < 0.3:
                cand["lane_lost"] = 3.0
        sign = line = a_ff = None
        if self.commands and self.commands[0] == "stop_at_next_bus_stop" and self.state != "STOPPED":
            sign, line, a_ff = self._stop_logic(img, v, dt, center, y_h)
            if self.stop_d is not None:
                cand["stop"] = math.sqrt(2 * A_STOP * max(self.stop_d, 0.0))
        a_tl = None
        if o["tlight"]:
            if not hasattr(self, "tl"):
                tl_n = 6 if o.get("fsd_smooth") else self.TL_N
                self.tl = dict(hist=deque(maxlen=tl_n), lost=0, col=None, d=None, meas=False, go=False, box=None)
            v_tl, a_tl = self._tl_logic(img, v, dt, center, y_h)
            if v_tl is not None:
                cand["tl"] = v_tl
        if self.state == "STOPPED":
            self._depart_logic(side, dt)
        if self.state == "STOPPED":
            cand["stop"] = 0.0
        # crosswalk: measured 6-30 m in IPM, then odometry until the bus front is past its 4 m depth
        if self.cw_d is not None:
            self.cw_d -= v * dt
        if self.lane.cw_X is not None:
            self.cw_d = self.lane.cw_X
            self.cw_unseen = 0.0
        elif self.cw_d is not None and o.get("cw_unseen_release"):
            self.cw_unseen = getattr(self, "cw_unseen", 0.0) + dt
            if self.cw_d > CW_SEEN_X_MIN and self.cw_unseen >= CW_UNSEEN_S:
                self.cw_d = None
        v_cw_eff = 6.5 if o.get("fsd_smooth") else V_CW
        if self.cw_d is not None:
            if self.cw_d < -4.0:
                self.cw_d = None
            else:
                cand["crosswalk"] = math.sqrt(v_cw_eff ** 2 + 2 * A_CW * max(self.cw_d - 2.0, 0.0))
        use_yolo = o["det_backend"] in ("yolo", "yolo11n")
        need_fs = (not use_yolo) or bool(o["lead_blind_hold"])
        fs = free_space(img, center, y_h) if (need_fs and center is not None) else None
        if fs is not None:
            fs["res"], fs["ds"] = res, self.gm.ds
            fs["veh_keep"] = [t.box for t in self.tracker.tracks if t.confirmed and t.hits >= 10]   # R7-5 veh_mc=False
            if o["sidewalk_roi"] and o["peds"]:
                P = self.bgp.update(img, center, y_h)
                add_profile_fg(fs, fg_mask(img, P, BackgroundProfile.band_image(center, y_h)))
        tk.append(time.perf_counter())
        if o["det_backend"] not in dl_detector.BACKENDS:
            raise ValueError(f"det_backend {o['det_backend']!r} not in {dl_detector.BACKENDS}")
        self._yolo_dets = None
        det_center = center if center is not None else np.zeros(3)
        if o.get("wp_head") == "active":
            wp_last = getattr(self, "_wp_last", None)
            if wp_last is not None and wp_last.get("mu") is not None:
                mu = np.asarray(wp_last["mu"], float)
                m_ok = np.isfinite(mu).all(axis=1) & (mu[:, 0] > 0.5)
                if m_ok.sum() >= 3 and float(mu[m_ok, 0].max()) >= 4.0:
                    xs = np.concatenate([[0.0], mu[m_ok, 0]])
                    ys = np.concatenate([[0.0], mu[m_ok, 1]])
                    try:
                        c_wp = np.polyfit(xs, ys, 2)
                        if np.isfinite(c_wp).all() and abs(c_wp[0]) < 0.08 and abs(c_wp[1]) < 0.8:
                            if o.get("fsd_smooth") and getattr(self, "_wp_det_center", None) is not None:
                                c_wp = 0.72 * self._wp_det_center + 0.28 * c_wp
                            det_center = c_wp
                            self._wp_det_center = c_wp
                    except Exception:
                        pass
            if det_center is center and getattr(self, "_wp_det_center", None) is not None and v < 0.5:
                det_center = self._wp_det_center
        if use_yolo:   # R7DL: swap only the detection stage (same dict formats downstream)
            nflat = len(fs.get("flat", [])) if fs else 0
            dets, pdets, occ = dl_detector.detect_all(img, det_center, y_h, fs)
            c_ = np.asarray(det_center, float)
            self._yolo_dets = (dets, [dict(q, Y=q["Y"] - float(np.polyval(c_, q["Z"]))) for q in pdets])
            if not o["peds"]:
                pdets, occ = [], []
        else:
            y_k = (C.CY - C.F * math.tan(self.pitch_est)) if (o["pitch_kf_lp"] and self.pitch_est is not None) else y_h
            dets = detect_vehicles(img, center, y_k, fs)    # R8-19: pitch-corrected horizon for lead cars (and peds below)
            nflat = len(fs.get("flat", [])) if fs else 0
            pdets, occ = detect_peds_occluders(img, center, y_h, fs) if o["peds"] else ([], [])
            if y_k != y_h:                                  # R8-19: occluders keep the fixed horizon; peds re-ranged
                for q in pdets:
                    x, y, w, h = q["box"]
                    if y + h - y_k > 0.5:
                        q["Z"] = C.F * C.CAM_H / (y + h - y_k); q["Y"] = (C.CX - (x + w / 2)) * q["Z"] / C.F
        self.fs_dbg, self.pdets_raw = fs, list(pdets)
        self.n_frame += 1
        if o["cutin"]:
            side_cen = det_center if o.get("wp_head") == "active" else center
            occ = self._side_vehicles(occ, side_cen, v, dt, res if (fs is None) else fs.get("res"))
        tk.append(time.perf_counter())
        self.tracker.update(dets, dt, fs.get("flat", [])[:nflat] if fs else (), v, self._near_clear(fs, center, y_h))
        if o["lead_vstruct"] and not (use_yolo and o.get("yolo_clean")):        # R8-6a: blob-detector shadow filter
            for t in self.tracker.tracks:
                if t.misses == 0:
                    if not hasattr(t, "Vs"):
                        t.Vs = deque(maxlen=10)
                    q = vertical_structure(img, t.box)
                    if q is not None:
                        t.Vs.append(q)
                    if o["lead_res_hold"] and res is not None:   # R8-7a: mc residual in the dilated box, per matched frame
                        if not hasattr(t, "Rs"):
                            t.Rs = deque(maxlen=10)
                        t.Rs.append(residual_score(res, t.box))
        if o["lead_ped_supp"]:   # R8-8a: a narrow vehicle track on a confirmed pedestrian (same range, ped box centre inside)
            pts = [p for p in self.peds.confirmed() if p.misses <= VP_MISS]   # is that pedestrian's blob, not a car: it must
            for t in self.tracker.tracks:                                      # not suppress the ped detections nor be the lead
                near = t.box[1] + t.box[3] >= C.IMG_H - 2   # bottom-clipped box: Z unreliable; ped_like is sticky
                t.ped_like = getattr(t, "ped_like", False) or (t.W_m < VP_W and t.Z < VP_Z and any(
                    (near or abs(p.Z - t.Z) < VP_DZ) and t.box[0] <= p.box[0] + p.box[2] / 2 <= t.box[0] + t.box[2] for p in pts))
        lead = self.tracker.lead()
        if o.get("lead_yolo_gate"):
            lead = self._lead_yolo_gate(lead, img, center, y_h)
        if not use_yolo:
            vboxes = [t.box for t in self.tracker.tracks if t.confirmed and not getattr(t, "ped_like", False)]
            if o["cutin"]:          # R7-3: parts of a moving side vehicle are not pedestrians either
                for t in self.side.tracks:
                    if t.confirmed and getattr(t, "moving", False) and (t.misses <= 3 or (t.Z < CUT_COAST_Z and t.misses <= 40)):
                        bx, by, bw, bh = t.box             # a near coasting vehicle moved on since its last box: widen 50 % each side
                        vboxes.append(t.box if t.misses <= 3 else (bx - bw // 2, by, 2 * bw, bh))
            # a pedestrian-shaped part of a tracked vehicle (rear window pillar, wheel+body edge) is that vehicle, not a pedestrian
            pdets = [p for p in pdets if not any(bx - 4 <= p["box"][0] + p["box"][2] / 2 <= bx + bw + 4 and
                                                 by - 4 <= p["box"][1] + p["box"][3] <= by + bh + 6 for bx, by, bw, bh in vboxes)]
        pflat = fs.get("flat", [])[nflat:] if fs else []
        ped_cen = det_center if o.get("wp_head") == "active" else center
        if o["ped_lane_frame"] and ped_cen is not None:     # R5: lateral position/velocity relative to the lane centre at Z
            pdets = [dict(p, Y=p["Y"] - float(np.polyval(ped_cen, p["Z"])), Ycam=p["Y"], cen=ped_cen) for p in pdets]
            pflat = [dict(f, Y=f["Y"] - float(np.polyval(ped_cen, f["Z"]))) for f in pflat]
        occ_near = self.occ_d is not None and self.occ_d < 15.0
        self.peds.update(pdets, dt, v, pflat, keep=self._in_cw_zone, fast_confirm=(use_yolo and occ_near))
        if o["ped_ytrend"] or o["ped_static"]:   # R8-8b: pitch-robust lateral trend from bearings (pixel column, pitch-free) and the
            for t in self.peds.tracks:   # dead-reckoned pose (yaw on curves would otherwise look like lateral motion)
                if t.misses:
                    continue
                if not hasattr(t, "yh"):
                    t.yh = deque(maxlen=YT_N)
                ex, ey, ep = self.pose
                t.yh.append((self.t_run, self.odo, ex + C.CAM_FWD * math.cos(ep), ey + C.CAM_FWD * math.sin(ep),
                             ep + math.atan((C.CX - (t.box[0] + t.box[2] / 2)) / C.F), t.Z))
                t.yfit = None
                if o["ped_static"]:
                    t.st = _static_test(t.yh, ep, self.t_run)
                if o["ped_ytrend"] and len(t.yh) >= YT_MIN and t.yh[-1][0] - t.yh[0][0] >= YT_SPAN and t.yh[-1][1] - t.yh[0][1] >= YT_ODO:
                    a = np.array(t.yh, float)       # bearing-only triangulation with known ego motion (pixel column + pose,
                    tt = a[:, 0] - a[-1, 0]         # no ground-row range, so no pitch), in the frame of the current heading:
                    c0, s0 = math.cos(ep), math.sin(ep)   # ped at (Xp, Y0 + vy t):  sin(th) Xp - cos(th) (Y0 + vy t) = sin(th) cx - cos(th) cy
                    cx = (a[:, 2] - a[-1, 2]) * c0 + (a[:, 3] - a[-1, 3]) * s0
                    cy = -(a[:, 2] - a[-1, 2]) * s0 + (a[:, 3] - a[-1, 3]) * c0
                    th = a[:, 4] - ep
                    sn, cs = np.sin(th), np.cos(th)
                    sol = np.linalg.lstsq(np.c_[sn, -cs, -cs * tt], sn * cx - cs * cy, rcond=None)[0]
                    t.yfit = float(sol[2]) if sol[0] > 1.0 else None
        tk.append(time.perf_counter())
        # stage times (ms): lane, mc diff, free-space+profile, blobs (veh+ped detect), tracking
        self.prof = dict(zip(("lane", "mc", "freespace", "blob", "track"), np.diff(tk) * 1000))
        if o["occ_phantom_rej"] and lead is not None:    # R8-2: the lead itself / blobs beyond the lead are not occluders
            lx, ly, lw, lh = lead.box
            def _ov(b):
                bx, by, bw, bh = b
                ix = max(0, min(bx + bw, lx + lw + 4) - max(bx, lx - 4)); iy = max(0, min(by + bh, ly + lh + 4) - max(by, ly - 4))
                return ix * iy / float(bw * bh)
            def _side(q):                               # the lead's own side face: next to its box (gap <= one box width)
                bx, by, bw, bh = q["box"]                  # at about its range
                gap = max(lx - (bx + bw), bx - (lx + lw), 0)
                return q["Z"] is not None and q["Z"] >= lead.Z - OCC_SIDE_DZ and gap <= lw and by < ly + lh and by + bh > ly
            occ = [q for q in occ if _ov(q["box"]) < 0.3 and (q["Z"] is None or q["Z"] <= lead.Z + OCC_BEYOND_LEAD) and not _side(q)]
        if o["occ_res_gate"]:     # R8-2b: decidable parallax (>= 1.5 px expected) but ~no mc residual = flat road surface
            occ = [q for q in occ if not (q.get("par") is not None and q["par"] >= OCC_PAR_MIN and q.get("res") is not None
                                          and q["res"] < OCC_RES_MIN)]
        if o["occ_vs1"]:   # R8-16 H2: one strong vertical edge (best single column >= 0.45): an oblique van shows its
            occ = [q for q in occ if q["Z"] is None or q["Z"] <= OCC_HOLD_Z or _vs1(img, q["box"]) >= OCC_VS1_MIN]   # rear edge
        if o["occ_vs"]:   # R8-16: appearance upright evidence (no ego motion needed): a far occluder blob needs both
            occ = [q for q in occ if q["Z"] is None or q["Z"] <= OCC_HOLD_Z   # side edges (vertical_structure >= 0.12);
                   or (vertical_structure(img, q["box"]) or 0.0) >= OCC_VS_MIN]   # lane_keep phantoms score 0.00-0.09
        # occlusion sight-distance limit
        if self.occ_d is not None:
            self.occ_d -= v * dt
        self.occ_hist.append(1 if occ else 0)
        zs = [o["Z"] for o in occ if o["Z"] is not None] if (sum(self.occ_hist) >= 3 or self.occ_d is not None) else []
        if C.OPTS["occ_bear"]:   # R8-11: a far blob counts only if a fixed ground point on its ray (range prior loose,
            ex, ey, ep = self.pose   # 0.6-1.5 Z) also projects into a blob's column span in >= 2 of the previous 8 frames
            cam = (ex + C.CAM_FWD * math.cos(ep), ey + C.CAM_FWD * math.sin(ep), ep)
            spans = [(math.atan((C.CX - q["box"][0] - q["box"][2]) / C.F), math.atan((C.CX - q["box"][0]) / C.F))
                     for q in occ if q["Z"] is not None and q["Z"] > OCC_HOLD_Z]
            keep = []
            for z in zs:
                if z <= OCC_HOLD_Z:
                    keep.append(z); continue
                qs = [q for q in occ if q["Z"] == z]
                th = cam[2] + math.atan((C.CX - qs[0]["box"][0] - qs[0]["box"][2] / 2) / C.F)
                pts = [(cam[0] + r * z * math.cos(th), cam[1] + r * z * math.sin(th)) for r in OCC_BR_R]
                n = 0
                for pc, sp in self.occ_bh:
                    ok = False
                    for px, py in pts:
                        dx, dy = px - pc[0], py - pc[1]
                        b = math.atan2(-dx * math.sin(pc[2]) + dy * math.cos(pc[2]), dx * math.cos(pc[2]) + dy * math.sin(pc[2]))
                        if any(lo - OCC_BR_PAD <= b <= hi + OCC_BR_PAD for lo, hi in sp):
                            ok = True; break
                    n += ok
                if n >= OCC_BR_N:
                    keep.append(z)
            self.occ_bh.append((cam, spans))
            zs = keep
            occ_keep = bool(zs) or any(q["Z"] is None for q in occ)
        elif C.OPTS["occ_far_consist"]:   # R8-10: a far blob counts only if seen at the same ground position (Z + odo) in >= 2
            g_now = [z + self.odo for z in (q["Z"] for q in occ) if z is not None]   # of the previous 4 frames
            zs = [z for z in zs if z <= OCC_HOLD_Z or sum(any(abs(z + self.odo - g) < max(OCC_CONS_DZ, OCC_CONS_REL * z) for g in gs)
                                                         for gs in self.occ_gh) >= OCC_CONS_N]
            self.occ_gh.append(g_now)
            occ_keep = bool(zs) or any(q["Z"] is None for q in occ)
        else:
            occ_keep = bool(occ)
        if zs and C.OPTS["occ_hold"] and self.occ_d is not None and min(zs) > self.occ_d + 3.0 and self.occ_d < OCC_HOLD_Z:
            self.occ_miss = 0       # R5: a farther occluder does not replace the dead-reckoned near one (its edge is still ahead)
        elif zs:   # R8-12 occ_mono: a refresh of a held occluder only moves it closer (odometry-advanced value vs new min)
            self.occ_d = min(zs) if not (C.OPTS["occ_mono"] and self.occ_d is not None) else min(self.occ_d, min(zs))
            self.occ_miss = 0
        elif occ_keep and self.occ_d is not None:
            self.occ_miss = 0
        elif not (o["occ_vs"] and v < OCC_STAND_V):   # R8-16: at standstill a missing blob is no evidence (mc needs motion)
            self.occ_miss += 1
        if self.occ_miss == 0 and occ:   # R8-13: image box of the nearest occluder blob of the last refresh
            q0 = min(occ, key=lambda q: 0.0 if q["Z"] is None else q["Z"])
            self.occ_box, self.occ_yin = q0["box"], q0.get("Y_in")
        # R5: a near occluder that leaves the image (clipped/too close) is dead-reckoned by odometry, not forgotten on
        # misses; the hidden region ends only when the bus front has passed its rear face by a car length (4.5 m prior)
        far_or_flaky = (self.occ_d is not None and self.occ_d > OCC_HOLD_Z) or not C.OPTS["occ_hold"]
        miss_lim = OCC_FAR_MISS if C.OPTS["occ_far_consist"] and self.occ_d is not None and self.occ_d > OCC_HOLD_Z else 20
        if C.OPTS["occ_bear_release"] and self.occ_d is not None:
            # R8-13: release on image evidence, not on the integrated (pitch-noisy) range: the blob left the side of the
            # frame (last box at an edge, then unseen 3 frames), or it went unseen 20 frames while it was inside the view
            bx, by, bw, bh = getattr(self, "occ_box", (0, 0, C.IMG_W, 0))
            edge = bx <= OCC_EDGE_PX or bx + bw >= C.IMG_W - OCC_EDGE_PX
            if ((edge and self.occ_miss >= OCC_EDGE_MISS) or (not edge and self.occ_miss > miss_lim)
                    or self.occ_d < -(OCC_PASS_M + OCC_PASS_CAP)):
                self.occ_d = None
        elif self.occ_d is not None and ((self.occ_miss > miss_lim and far_or_flaky) or
                                       self.occ_d < (-OCC_PASS_M if C.OPTS["occ_hold"] else -1.0)):
            self.occ_d = None
        if self.occlusion_limit and self.occ_d is not None:
            yin = getattr(self, "occ_yin", None)
            if o.get("fsd_smooth"):
                # Smooth urban caution ONLY for close right-curb occluders (e.g. S3 parked van): cap gently to 5.5 m/s
                if self.occ_d <= 22.0 and yin is not None and -2.65 <= yin <= -0.35:
                    cand["occlusion"] = max(5.5, math.sqrt(5.5 ** 2 + 2 * 1.0 * max(self.occ_d - 10.0, 0.0)))
            else:
                cand["occlusion"] = math.sqrt(2 * A_OCC * max(self.occ_d, D_OCC_MIN))
                if o["occ_vcap"] and self.occ_d <= OCC_VCAP_Z and yin is not None and abs(yin) <= OCC_VCAP_Y:
                    cand["occlusion"] = min(cand["occlusion"], occ_vcap())   # R8-20
        # pedestrians
        a_ped, ped_info = None, []
        fsd = bool(o.get("fsd_smooth"))
        for t in self.peds.confirmed():
            guard_key = self._s2_guard_track_key(t) if s2_guard_enabled else None
            guard_track = bool(s2_guard_enabled and self._s2_yield_guard.matches_key(guard_key))
            if s2_diag_enabled:
                last_hit_before = getattr(t, "last_hit", None)
                latch_reason = None
            if C.OPTS.get("ped_far_gate") and getattr(t, "box", None) is not None:
                t.green = _green_share(img, t.box)              # R16 (CARLA R16 route9 overlay_068: a flower-bed plant)
            if (C.OPTS["ped_unseen_release"] and t.misses * dt >= (0.6 if fsd else UNSEEN_S) and t.Z > C.BLIND_Z + 0.6
                    and abs(t.Y) < C.CORRIDOR_HALF and not guard_track):
                t.last_hit = None
                if s2_diag_enabled:
                    self._s2_note_ped_risk(t, False, "unseen_release", float("inf"), t.Z / max(v, 0.5))
                    self._s2_note_ped_latch(t, False, False, C.OPTS["yield_latch"],
                                            last_hit_before, "unseen_release")
                ped_info.append((t, False, float("inf"), 0.0))
                continue
            hit, t_enter, t_arr = self._ped_conflict(t, v)
            raw_hit = bool(hit)
            if s2_guard_enabled and raw_hit:
                s2_guard_raw_hits.append(guard_key)
                s2_guard_brake_applied = True
            if guard_track:
                hit = True
                s2_guard_brake_applied = True
                if s2_diag_enabled:
                    latch_reason = "s2_guard_hold"
            elif C.OPTS["yield_latch"]:                    # R5: one noisy dY frame must not release the brake
                if fsd:
                    # Clean post-crossing release: once ped is >0.55 m outside corridor and NOT walking back in, release cleanly!
                    cleared = (abs(t.Y) > C.CORRIDOR_HALF + 0.55 and t.Y * t.dY >= -0.25)
                    hold_s = 0.25 if cleared else 0.75
                    if hit:
                        t.last_hit = 0
                    elif getattr(t, "last_hit", None) is not None:
                        t.last_hit += 1
                        if cleared and t.last_hit * dt > 0.25:
                            t.last_hit = None
                            hit = False
                            if s2_diag_enabled:
                                latch_reason = "cleared_release"
                        else:
                            hit = t.last_hit * dt <= hold_s
                            if s2_diag_enabled:
                                latch_reason = "hold_active" if hit else "hold_expired"
                else:
                    away = t.Y * t.dY > 0 and abs(t.dY) > 0.3 and abs(t.Y) > C.CORRIDOR_HALF + 1.35
                    if hit:
                        t.last_hit = 0
                    elif getattr(t, "last_hit", None) is not None and not away:
                        t.last_hit += 1
                        hit = t.last_hit * dt <= YIELD_HOLD_S
                    if s2_diag_enabled and not raw_hit and last_hit_before is not None:
                        if away:
                            latch_reason = "away_release"
                        else:
                            latch_reason = "hold_active" if hit else "hold_expired"
            if s2_diag_enabled:
                if latch_reason is None:
                    if raw_hit:
                        latch_reason = "risk_hit_refresh" if C.OPTS["yield_latch"] else "risk_hit_no_latch"
                    elif last_hit_before is None:
                        latch_reason = "no_active_latch"
                    else:
                        latch_reason = "hold_active" if hit else "hold_expired"
                self._s2_note_ped_latch(t, raw_hit, hit, C.OPTS["yield_latch"],
                                        last_hit_before, latch_reason)
            ped_info.append((t, hit, t_enter, t_arr))
            if hit:
                if fsd:
                    # Smooth comfortable pedestrian stopping profile (still maintains 3.0-4.2 m safe margin, cuts jerk 2x!)
                    d_comf = max(t.Z - 7.5, 0.0)
                    cand["ped"] = min(cand.get("ped", 99.0), math.sqrt(2.0 * 2.2 * d_comf))
                    d_em = max(t.Z - 4.4, 0.25)
                    a_req = v * v / (2.0 * d_em)
                    if a_req > 2.2:
                        a_cap_ped = -4.5 if t.Z > 6.5 else -9.0
                        a_ped = min(a_ped if a_ped is not None else 0.0, max(a_cap_ped, -1.15 * a_req))
                else:
                    d = t.Z - D_PED_STOP
                    cand["ped"] = min(cand.get("ped", 99.0), math.sqrt(2 * A_PED * max(d, 0.0)))
                    a_req = v * v / (2 * max(d, 0.1))
                    if a_req > A_PED:
                        a_ped = min(a_ped if a_ped is not None else 0.0, -1.2 * a_req)
        if s2_guard_enabled:
            guard_tracks = []
            for t in self.peds.tracks:
                guard_tracks.append({
                    "key": self._s2_guard_track_key(t),
                    "confirmed": bool(getattr(t, "confirmed", False)),
                    "misses": int(getattr(t, "misses", 0)),
                    "Y": getattr(t, "last_seen_Y", t.Y), "Z": getattr(t, "last_seen_Z", t.Z),
                    "dY": t.dY, "box": getattr(t, "box", None),
                })
            guard_persons = [{"Y": p.get("Y"), "Z": p.get("Z"), "box": p.get("box")} for p in pdets]
            s2_guard_state = self._s2_yield_guard.update(
                now_s=self.t_run, dt=dt, ego_speed=v, tracks=guard_tracks,
                raw_hit_keys=s2_guard_raw_hits,
                fresh_inference=bool(use_yolo and not self.det_reused),
                person_dets=guard_persons, occlusion_clear=not occ_near,
                ped_pad=float(C.OPTS.get("ped_corridor_pad", 0.35)),
            )
            guard_for_control = bool(s2_guard_was_active or s2_guard_state["active"] or s2_guard_raw_hits)
            if guard_for_control:
                guard_z = s2_guard_state.get("held_range_m")
                if not s2_guard_brake_applied:
                    guard_z = 0.0 if guard_z is None else max(0.0, float(guard_z))
                    s2_guard_brake_range = guard_z
                    if fsd:
                        d_comf = max(guard_z - 7.5, 0.0)
                        cand["ped"] = min(cand.get("ped", 99.0), math.sqrt(2.0 * 2.2 * d_comf))
                        d_em = max(guard_z - 4.4, 0.25)
                        a_req = v * v / (2.0 * d_em)
                        if a_req > 2.2:
                            a_cap_ped = -4.5 if guard_z > 6.5 else -9.0
                            a_ped = min(a_ped if a_ped is not None else 0.0, max(a_cap_ped, -1.15 * a_req))
                    else:
                        d = guard_z - D_PED_STOP
                        cand["ped"] = min(cand.get("ped", 99.0), math.sqrt(2 * A_PED * max(d, 0.0)))
                        a_req = v * v / (2 * max(d, 0.1))
                        if a_req > A_PED:
                            a_ped = min(a_ped if a_ped is not None else 0.0, -1.2 * a_req)
                cand["ped"] = min(cand.get("ped", 99.0), max(0.0, float(v)))
        src = min(cand, key=cand.get)
        v_tgt = cand[src]
        accel = self.pid.step(v_tgt - v, dt, meas=v)
        if self.state == "APPROACH" and a_ff is not None and a_ff < accel:
            accel, src = a_ff, "stop"
        if a_tl is not None and a_tl < accel:
            accel, src = a_tl, "tl"
        if self.cw_d is not None and v > v_cw_eff and self.cw_d > 0:   # feed-forward: reach v_cw_eff 2 m before the zebra
            a_cw = (v_cw_eff ** 2 - v * v) / (2 * max(self.cw_d - 2.0, 0.5))
            if o.get("cw_ff_cap") or fsd:
                a_cw = max(a_cw, -1.2 if fsd else -A_CW_FF_MAX)
            if a_cw < accel:
                accel, src = a_cw, "crosswalk"
        if (not fsd) and C.OPTS["occ_hold"] and self.occlusion_limit and self.occ_d is not None:
            v_edge = math.sqrt(2 * A_OCC * D_OCC_MIN)
            if v > v_edge:
                a_occ = (v_edge ** 2 - v * v) / (2 * max(self.occ_d, 0.5))
                if C.OPTS["occ_ff_gate"] and a_occ > -A_OCC:
                    a_occ = None if C.OPTS["occ_ff_skip"] else 0.0
                if a_occ is not None and a_occ < accel:
                    accel, src = a_occ, "occlusion"
        if o["cutin"] and o["cutin_swap"] and self.cutin is not None and (lead is None or self.cutin.Z < lead.Z):
            lead = self.cutin            # R7-3 pre-swap: the cutting-in vehicle is the ACC target before it is in the lane
        a_acc, acc_lead = None, lead
        if (lead is not None and self.alt and self.state != "CRUISE" and self.stop_d is not None
                and abs(lead.Z - (self.stop_d + D0)) < 2.5 and lead.Z > D0 - 0.5):
            acc_lead = None
        elif (o["alt_clip_lead"] and lead is not None and self.alt and self.state != "CRUISE" and self.stop_d is not None
              and self.stop_d < ALT_CLIP_D and lead.box[1] + lead.box[3] >= C.IMG_H - 2):
            acc_lead = None
        if acc_lead is not None:
            gap, v_rel = lead.Z, lead.dZ
            d0_acc = float(o["acc_d0"]) if o.get("acc_d0") is not None else (4.0 if o["d0_legacy"] else D0)
            d_des = d0_acc + T_GAP * v
            a_acc = K_GAP * (gap - d_des) + K_V * v_rel
            if v_rel < 0:
                a_req = v_rel * v_rel / (2 * max(gap - 2.0, 0.1))
                if a_req > 1.5:
                    a_acc = min(a_acc, -1.2 * a_req)
            if gap < d0_acc and v < 1.2:
                a_acc = min(a_acc, -1.5)
            if v < 0.3 and gap < d_des + 1.0 and a_acc < 0.3:
                a_acc = min(a_acc, -1.0)
            if a_acc < accel:
                accel, src = a_acc, "lead"
        if a_ped is not None and a_ped < accel:
            accel, src = a_ped, "ped"
        if o["occ_far_coast"] and src == "occlusion" and self.occ_d is not None and self.occ_d > OCC_FAR_Z:
            accel = max(accel, -OCC_FAR_DEC)
        if v_tgt < 0.05:
            accel = min(accel, -2.0)
        a_lim = A_EMERG if (src == "ped" and a_ped is not None and a_ped < -A_MAX) else A_MAX
        accel = max(accel, -a_lim)
        if fsd:
            # Clean standstill hold ONLY when actively held by lead/ped/tl
            if v < 0.20 and src in ("lead", "ped", "tl") and accel < 0.35:
                accel = -1.25
            else:
                # True close-range emergency bypasses jerk limiter; medium-range ACC/ped ramps smoothly
                min_hit_ped_z = min((p.Z for p, h, _, _ in ped_info if h), default=99.0)
                if s2_guard_brake_range is not None:
                    min_hit_ped_z = min(min_hit_ped_z, s2_guard_brake_range)
                lead_emerg = (src == "lead" and acc_lead is not None and acc_lead.Z < 6.0 and accel < -3.0)
                ped_emerg = (src == "ped" and min_hit_ped_z < 6.5 and accel < -3.0)
                emerg = lead_emerg or ped_emerg or (v_tgt < 0.05 and v < 0.35)
                if not emerg:
                    if -0.45 < accel < 0.18 and v > 0.6 and src not in ("stop", "tl", "ped", "lead"):
                        accel = 0.0
                    a_prev = getattr(self, "_accel_prev", accel)
                    max_up = 2.6 * dt
                    max_dn = (7.2 if src in ("ped", "lead") else 6.0) * dt
                    accel = float(np.clip(accel, a_prev - max_dn, a_prev + max_up))
                # Step cleanly across adapter's v<0.05 hold deadzone (-0.08..0.0) so brake=1.0 never flickers on launch!
                if v < 0.12 and -0.10 < accel <= 0.02:
                    accel = 0.22 if v_tgt > 0.3 else -0.25
            # Post-limiter clamp: occlusion/cruise must NEVER carry residual hard-brake from prior lead/ped state!
            if src in ("occlusion", "cruise") and accel < -0.42:
                accel = -0.42
            self._accel_prev = accel
        if guard_for_control:
            guard_accel_limit = (-1.25 if fsd else -1.0) if v < 0.20 else 0.0
            if accel > guard_accel_limit:
                accel = guard_accel_limit
                src = "ped"
                if fsd:
                    self._accel_prev = accel
        self.steer_prev = steer
        if o.get("odo_delay"):
            self.st_hist = (getattr(self, "st_hist", [0.0] * 8) + [steer])[-8:]
        yolo_viz = dl_detector.viz_all(img, det_center, y_h) if use_yolo else []
        wp_mu = (getattr(self, "_wp_last", None) or {}).get("mu")
        self.dbg = dict(res=res, center=center, conf=conf, bev=bev, sign=sign, line=line, v_tgt=v_tgt, state=self.state,
                        stop_d=self.stop_d, steer=steer, y_h=y_h, dets=dets, lead=lead, a_acc=a_acc,
                        brake_src=src if accel < -0.5 else None, pdets=pdets, occ=occ, ped_info=ped_info,
                        yolo_viz=yolo_viz, wp_mu=wp_mu,
                        cw_d=self.cw_d, occ_d=self.occ_d, vp_raw=self.lane.vp_raw, pitch_est=self.pitch_est,
                        alt=self.alt, box=self.box, v_src=min(cand, key=cand.get), accel_src=src,
                        junction=self.jn.state if hasattr(self, "jn") else None,
                        lane_change=self.lc.state if hasattr(self, "lc") else None, tl=dict(self.tl, hist=None) if o["tlight"] else None)
        if s2_guard_enabled:
            self.dbg["s2_yield_guard"] = s2_guard_state
        if s2_diag_enabled:
            try:
                diag_frame = getattr(self, "_s2_diag_frame", None)
                if use_yolo and not self.det_reused and diag_frame is not None:
                    self._s2_yolo_inference_frame = int(diag_frame)
                self.dbg["s2_diagnostics"] = {
                    "frame": diag_frame,
                    "detector_mode": ("not_used" if not use_yolo else ("cache_reuse" if self.det_reused else "inference")),
                    "cache_reused": bool(self.det_reused) if use_yolo else False,
                    "inference_frame": getattr(self, "_s2_yolo_inference_frame", None) if use_yolo else None,
                    "raw_pedestrians": dl_detector.diagnostic_raw_persons() if use_yolo else None,
                    "risk_by_track": self._s2_diag_risk,
                    "latch_by_track": self._s2_diag_latches,
                    "error": getattr(self, "_s2_diag_error", None),
                }
            except Exception as exc:
                self._s2_diag_error = f"{type(exc).__name__}: {exc}"
                self.dbg["s2_diagnostics"] = {"error": self._s2_diag_error}
        return steer, accel
