"""IoU association + cv2.KalmanFilter (constant velocity) on [u, Z, w]. Two TTCs: size-based tau = w/(dw/dt) and Z/(-dZ/dt)."""
from collections import deque
import numpy as np
import cv2
from .. import config as C

def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-9)

BLIND_HOLD_Z = C.BLIND_Z + 1.0   # m, = ACC d0: a confirmed lead lost nearer than this is held (R6)
HOLD_HITS = 15                   # matched frames (0.75 s) before a track may be held: no hold for short-lived phantoms
UP_N = 3                         # frames with decided-upright mc residual: a static shadow band (bus slow, no parallax) is not held
LAT_V_MAX = 0.5                  # m/s: a stopped lead car does not move sideways; a crossing pedestrian (1.5 m/s) does
CLEAR_N = 5                      # frames of clear near ego-lane road needed to release a held lead (R6)
H_LEAD_MIN = 1.15               # m, R7-2 lead_hgate: median rear-face height h*Z/f over the last H_N unclipped matches.
H_N = 7                          #   Car 1.5 m tall: true dets 5th pct 1.25 m; flat shadow/noise blobs 3L/(Z+L) ~0.6-1.1 m
PITCH_ZK = 0.003                 # 1/m, R8-1: foot-row range error from +-0.5 deg pitch ~ Z^2 * 0.0087 / H / sqrt(2) (1.9 m at 25 m, 0.1 m at 6 m)
M_OF, N_OF = 3, 5        # M-of-N confirmation: 3 hits within the last 5 frames (latched once reached)

class Track:
    _next = 0
    flat_n = 0

    def __init__(self, det, Z, dt):
        self.id = Track._next; Track._next += 1
        kf = cv2.KalmanFilter(6, 3)
        kf.transitionMatrix = np.eye(6, dtype=np.float32)
        for i in range(3):
            kf.transitionMatrix[i, i + 3] = dt
        kf.measurementMatrix = np.eye(3, 6, dtype=np.float32)
        kf.processNoiseCov = np.diag([1, 0.05, 1, 20, 4, 10]).astype(np.float32) * dt
        kf.measurementNoiseCov = np.diag([4, 0.5, 4]).astype(np.float32)
        kf.errorCovPost = np.diag([10, 4, 10, 100, 25, 100]).astype(np.float32)
        x, y, w, h = det["box"]
        kf.statePost = np.array([[x + w / 2], [Z], [w], [0], [0], [0]], np.float32)
        self.kf, self.box, self.hits, self.misses = kf, det["box"], 1, 0
        self.hist, self.confirmed = deque([1], maxlen=N_OF), False
        self.W_m = w * Z / C.F
        self.blind, self.clear_n, self.up_n = False, 0, int(bool(det.get("mc_up")))
        self.lat_v = 0.0
        self.last_seen_v_own = 0.0
        self.last_seen_Z = float(Z)
        self.ego_stop_misses = 0
        self.Hs = deque([h * Z / C.F] if det["Z_ground"] is not None else [], maxlen=H_N)

    @property
    def Z(self): return float(self.kf.statePost[1, 0])
    @property
    def dZ(self): return float(self.kf.statePost[4, 0])
    def pred_box(self):
        """Last box scaled about its bottom centre to the predicted width/centre (for IoU association)."""
        x, y, w, h = self.box
        st = self.kf.statePre if self.kf.statePre is not None else self.kf.statePost
        u, wp = float(st[0, 0]), max(2.0, float(st[2, 0]))
        k = wp / max(w, 1)
        return (u - wp / 2, y + h - h * k, wp, h * k)

    def ttc_range(self):
        return self.Z / -self.dZ if self.dZ < -0.05 else float("inf")
    def ttc_size(self):
        w, dw = float(self.kf.statePost[2, 0]), float(self.kf.statePost[5, 0])
        return w / dw if dw > 0.05 else float("inf")

VS_MIN_N, VS_FLAT, VS_UPRIGHT, VS_ZMIN = 6, 0.12, 0.30, 8.0   # R8-6a lead_vstruct (median of the last <= 10 scores)
VS_FLAT_LATCH, VS_UPRIGHT_FLAT = 20, 0.40                     # flat latch after 20 flat frames; un-latch needs >= 0.40
RS_Z, RS_MIN_N, RS_FLAT = 24.0, 5, 0.1   # R8-7a lead_res_hold: far, not yet latched, flat score and every residual < 0.1 (last <= 10)
VS_A = 2.0     # m/s^2, R8-6c: a flat-latched track is still a lead inside comfortable stopping distance + VS_ZMIN

class Tracker:
    def __init__(self):
        self.tracks = []

    @staticmethod
    def measure_Z(det, track=None):
        if det["Z_ground"] is not None:
            return det["Z_ground"]
        if track is not None:                                  # bottom edge below image: size ranging with learned width
            return C.F * track.W_m / det["box"][2]
        return None

    def update(self, dets, dt, flat=(), v_ego=0.0, near_clear=False):
        self.v_ego = v_ego              # R8-6c: lead_vstruct keeps any track inside v^2/(2 VS_A) + VS_ZMIN
        # tracks verified flat by motion-compensated differencing in 3 consecutive frames are dropped, not coasted
        for t in self.tracks:
            t.flat_n = t.flat_n + 1 if any(iou(t.box, f["box"]) > 0.3 for f in flat) else 0
        self.tracks = [t for t in self.tracks if t.flat_n < 3]
        for t in self.tracks:
            t.kf.predict()
        used = set()
        for t in sorted(self.tracks, key=lambda t: t.Z):
            best, bi = 0.2, None
            for i, d in enumerate(dets):
                Zm = self.measure_Z(d, t)
                if Zm is None or abs(Zm - t.Z) > max(3.0, 0.3 * t.Z):      # range gate
                    continue
                if i not in used and iou(t.pred_box(), d["box"]) > best:
                    best, bi = iou(t.pred_box(), d["box"]), i
            if bi is None:
                t.misses += 1
                t.hist.append(0)
                if C.OPTS["lead_blind_hold"] and t.confirmed and (t.blind or (t.Z < BLIND_HOLD_Z and t.hits >= HOLD_HITS and t.up_n >= UP_N
                                                                   and t.lat_v < LAT_V_MAX)):
                    # R6: lost inside d0 (bottom edge below the image). Objects do not teleport: keep it, assume it is
                    # stopped (conservative): range shrinks by ego odometry, closing speed = ego speed
                    t.blind = True
                    t.clear_n = t.clear_n + 1 if near_clear else 0
                    st = t.kf.statePost.copy()
                    st[1, 0] -= v_ego * dt; st[4, 0] = -v_ego; st[3, 0] = st[5, 0] = 0.0
                    t.kf.statePost = st; t.kf.statePre = st.copy()
                    continue
                fsd_yolo = bool(C.OPTS.get("fsd_smooth")) and bool(C.OPTS.get("yolo_clean"))
                if fsd_yolo and t.confirmed and t.hits >= 3 and t.Z < 11.5:
                    # Rain/close-bumper dropout persistence for YOLO-confirmed lead vehicles (bounded so never stalls)
                    if v_ego < 0.25:
                        t.ego_stop_misses = getattr(t, "ego_stop_misses", 0) + 1
                    else:
                        t.ego_stop_misses = 0
                    v_own = max(0.0, float(getattr(t, "last_seen_v_own", 0.0)))
                    if v_ego >= 0.25 and (v_own <= 2.2 or float(t.kf.statePost[4, 0]) < -0.5):
                        v_close = max(float(v_ego) - v_own, 0.0)
                        st = t.kf.statePost.copy()
                        st[1, 0] = max(0.5, float(st[1, 0]) - v_close * dt)
                        st[4, 0] = min(float(st[4, 0]) * 0.90, -v_close)
                        st[3, 0] *= 0.80
                        st[5, 0] *= 0.80
                        t.kf.statePost = st
                        t.kf.statePre = st.copy()
                    else:
                        t.kf.statePost = t.kf.statePre.copy()
                        t.kf.statePost[3:] *= 0.88
                    continue
                t.kf.statePost = t.kf.statePre.copy()
                damp = 0.90 if (fsd_yolo and t.confirmed and t.Z < 24.0) else 0.8
                t.kf.statePost[3:] *= damp                                   # damp velocity while coasting (no phantom closing)
                continue
            used.add(bi)
            d = dets[bi]
            Z = self.measure_Z(d, t)
            x, y, w, h = d["box"]
            t.kf.correct(np.array([[x + w / 2], [Z], [w]], np.float32))
            if d["Z_ground"] is not None:
                t.W_m = 0.9 * t.W_m + 0.1 * w * Z / C.F
                t.Hs.append(h * Z / C.F)
            t.box, t.hits, t.misses = d["box"], t.hits + 1, 0
            t.blind, t.clear_n, t.ego_stop_misses = False, 0, 0
            t.last_seen_Z = float(Z)
            t.last_seen_v_own = max(0.0, float(v_ego) + float(t.kf.statePost[4, 0]))
            t.up_n += int(bool(d.get("mc_up")))
            t.lat_v = abs(float(t.kf.statePost[3, 0])) * max(Z, 0.5) / C.F        # lateral speed m/s at last match
            t.hist.append(1)
            t.confirmed = t.confirmed or sum(t.hist) >= (M_OF if C.OPTS["mofn"] else 1)
        for i, d in enumerate(dets):
            Z = self.measure_Z(d)
            if i not in used and Z is not None:
                self.tracks.append(Track(d, Z, dt))
        # keep close tracks alive longer: losing a near lead must not cause acceleration into it
        # R6: a held (blind) lead is released only on positive evidence that it left: the near ego-lane road is clear for
        # CLEAR_N frames AND a confirmed vehicle is seen again farther ahead (the lead re-acquired as it drove off).
        # Near-road clearance alone is not enough: a car closer than ~2.7 m is entirely below the image bottom row.
        ahead = lambda t: any(o is not t and o.confirmed and not o.blind and o.misses == 0 and o.Z > t.Z for o in self.tracks)
        fsd_yolo = bool(C.OPTS.get("fsd_smooth")) and bool(C.OPTS.get("yolo_clean"))
        def _keep_veh(t):
            if t.blind:
                return not (t.clear_n >= CLEAR_N and ahead(t))
            if fsd_yolo:
                if t.Z < 11.5:
                    return t.misses <= 30 and getattr(t, "ego_stop_misses", 0) <= 14
                if t.Z < 24.0:
                    return t.misses <= 12
                return t.misses <= 10
            return t.misses <= (40 if t.Z < 12 else 10)
        self.tracks = [t for t in self.tracks if _keep_veh(t)]

    def lead(self):
        conf = [t for t in self.tracks if t.confirmed and not (C.OPTS["lead_ped_supp"] and getattr(t, "ped_like", False))]
        if C.OPTS["lead_hgate"]:     # R7-2: a confirmed track lower than a car (flat shadow / noise blob) is not a lead
            conf = [t for t in conf if not t.Hs or float(np.median(t.Hs)) >= H_LEAD_MIN]
        if C.OPTS["lead_vstruct"]:      # R8-6a: latched flat evidence (no side edges, >= 20 frames) beyond 8 m -> not a lead; once a
            # R8-6c: an unlatched low score no longer drops the track (s6 ON s500: real stopped car scored 0.0 at 24-34 m
            #   for 12 frames, lost as lead -> ACC released -> stop overshoot 0.58 -> 0.73 m)
            keep = []                     # track showed upright structure it is latched upright and never dropped
            for t in conf:
                vs = getattr(t, "Vs", ())
                med = float(np.median(vs)) if len(vs) >= VS_MIN_N else None
                if med is not None and med < VS_FLAT:
                    t.vs_flat_n = getattr(t, "vs_flat_n", 0) + 1
                if getattr(t, "vs_flat_n", 0) >= VS_FLAT_LATCH and not getattr(t, "upright", False):
                    t.vs_flat = True              # seen flat >= 1 s: stays flat unless clearly upright (>= 0.40) later
                if med is not None and med >= (VS_UPRIGHT_FLAT if getattr(t, "vs_flat", False) else VS_UPRIGHT):
                    t.upright, t.vs_flat = True, False
                z_keep = VS_ZMIN + getattr(self, "v_ego", 0.0) ** 2 / (2 * VS_A)   # R8-6c: never drop inside stopping range
                rs = getattr(t, "Rs", ())
                hold = (C.OPTS["lead_res_hold"] and t.Z > max(RS_Z, z_keep) and med is not None and med < VS_FLAT
                        and len(rs) >= RS_MIN_N and max(rs) < RS_FLAT)   # R8-7a: early hold-off before the latch (max over <= 10)
                if getattr(t, "upright", False) or t.Z <= z_keep or not (getattr(t, "vs_flat", False) or hold):   # R8-6c: only the latch drops
                    keep.append(t)
            conf = keep
        return min(conf, key=lambda t: t.Z) if conf else None


def _ped_far(Z, v):
    """R8-1 ped_bearing_y range gate; R8-2 ped_bear_vmin: below 0.3 m/s (stopped / creeping) the old measurement is used."""
    return C.OPTS["ped_bearing_y"] and Z > C.OPTS["ped_bearing_z"] and not (C.OPTS["ped_bear_vmin"] and v < 0.3)

def _ped_q(Z, dt, v=10.0):
    """R8-1 ped_bearing_y beyond C.OPTS["ped_bearing_z"]: own range speed of a pedestrian ~0 (ego motion is compensated), so the
    pitch swing of the per-frame foot-row Z is not followed (process noise on dZ 2.0 -> 0.1)."""
    qz = 0.1 if _ped_far(Z, v) else 2.0
    return np.diag([0.05, 0.05, qz, 2.0]).astype(np.float32) * dt

class PedTrack:
    flat_n = 0
    """cv2.KalmanFilter constant velocity on [Z, Y, dZ, dY] (camera frame, Y left). dY = lateral velocity."""
    def __init__(self, det, dt, v=10.0):
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        far = _ped_far(det["Z"], v)
        kf.processNoiseCov = _ped_q(det["Z"], dt, v)
        kf.measurementNoiseCov = np.diag([max(0.3, 0.03 * det["Z"]) ** 2, 0.15 ** 2]).astype(np.float32)
        kf.errorCovPost = (np.diag([max(1.0, (PITCH_ZK * det["Z"] ** 2) ** 2), 0.3, 0.5, 4]) if far
                           else np.diag([1, 0.3, 25, 4])).astype(np.float32)            # R8-1: Z = running mean, dZ ~ 0
        kf.statePost = np.array([[det["Z"]], [det["Y"]], [0], [0]], np.float32)
        self.kf, self.box, self.misses = kf, det["box"], 0
        self.hits = 1
        self.hist, self.confirmed = deque([1], maxlen=N_OF), False
        self.last_seen_Y = float(det["Y"])
        self.last_seen_Z = float(det["Z"])
        self.last_seen_dY = 0.0
        self.released = False
        self.seen_in_corridor = bool(abs(self.last_seen_Y) < C.CORRIDOR_HALF + 0.45 and self.last_seen_Z < 8.5)

    Z = property(lambda self: float(self.kf.statePost[0, 0]))
    Y = property(lambda self: float(self.kf.statePost[1, 0]))
    dY = property(lambda self: float(self.kf.statePost[3, 0]))

class PedTracker:
    def __init__(self):
        self.tracks = []

    def update(self, dets, dt, v_ego=0.0, flat=(), keep=lambda t: False, fast_confirm=False):
        for t in self.tracks:
            t.flat_n = t.flat_n + 1 if any(abs(f["Z"] - t.Z) < max(1.5, 0.15 * t.Z) and abs(f["Y"] - t.Y) < 0.8 for f in flat) else 0
        self.tracks = [t for t in self.tracks if t.flat_n < 3]
        for t in self.tracks:
            t.kf.statePost[0, 0] -= v_ego * dt          # ego-motion compensation: state is the pedestrian's own motion
            if C.OPTS["ped_bearing_y"]:
                t.kf.processNoiseCov = _ped_q(t.Z, dt, v_ego)
            t.kf.predict()
        used = set()
        fsd = bool(C.OPTS.get("fsd_smooth"))
        for t in self.tracks:
            zp, yp = float(t.kf.statePre[0, 0]), float(t.kf.statePre[1, 0])
            z_gate = max(2.0, 0.2 * zp) + (0.25 * min(t.misses, 6) if fsd else 0.0)
            y_gate = 1.0 + (0.15 * min(t.misses, 6) if fsd else 0.0)
            best, bi = None, None
            for i, d in enumerate(dets):
                if i in used or abs(d["Z"] - zp) > z_gate or abs(d["Y"] - yp) > y_gate:
                    continue
                c = abs(d["Z"] - zp) / z_gate + abs(d["Y"] - yp)
                if best is None or c < best:
                    best, bi = c, i
            if bi is None:
                t.misses += 1; t.hist.append(0)
                t.kf.statePost = t.kf.statePre.copy()
                if C.OPTS["ped_blind_hold"]:
                    t.kf.statePost[2, 0] *= 0.75                 # R5: no evidence of range motion while coasting
                    exiting = (
                        fsd and t.confirmed
                        and abs(getattr(t, "last_seen_Y", 0.0)) >= 0.60
                        and (getattr(t, "last_seen_Y", 0.0) * getattr(t, "last_seen_dY", 0.0) > 0.0)
                        and abs(getattr(t, "last_seen_dY", 0.0)) >= 0.55
                    )
                    # Let confirmed outward-exiting crossers finish clearing the corridor; damp inward/sidewalk misses sharply
                    t.kf.statePost[3, 0] *= (0.90 if exiting else 0.60)
                continue
            used.add(bi)
            d = dets[bi]
            ym, zr = d["Y"], 0.03
            if _ped_far(zp, v_ego):   # R8-1: Y = bearing * track Z (pitch-free), lane frame at that Z
                ym = d.get("Ycam", d["Y"]) * zp / d["Z"]
                if d.get("cen") is not None:
                    ym -= float(np.polyval(d["cen"], zp))
                zr = max(zr, PITCH_ZK * d["Z"])
            t.kf.measurementNoiseCov = np.diag([max(0.3, zr * d["Z"]) ** 2, (0.02 * d["Z"]) ** 2 + 0.01]).astype(np.float32)
            t.kf.correct(np.array([[d["Z"]], [ym]], np.float32))
            t.box, t.misses = d["box"], 0
            t.hits = getattr(t, "hits", 0) + 1
            t.released = False
            t.last_seen_Y = float(ym)
            t.last_seen_Z = float(d["Z"])
            if t.hits >= 2:
                t.last_seen_dY = float(t.kf.statePost[3, 0])
            if abs(t.last_seen_Y) < C.CORRIDOR_HALF + 0.45 and t.last_seen_Z < 8.5:
                t.seen_in_corridor = True
            elif abs(t.last_seen_Y) > C.CORRIDOR_HALF + 0.75:
                t.seen_in_corridor = False
            t.hist.append(1)
            need_hits = 2 if (fast_confirm and d["Z"] < 16.5 and abs(ym) < C.CORRIDOR_HALF + 1.2) else (M_OF if C.OPTS["mofn"] else 1)
            t.confirmed = t.confirmed or sum(t.hist) >= need_hits
        for i, d in enumerate(dets):
            if i not in used:
                self.tracks.append(PedTrack(d, dt, v_ego))
        # near tracks coast longer ONLY if actually observed inside the corridor near the camera blind zone;
        # outside-corridor / sidewalk detections drop quickly so they never hallucinate crossing into the lane
        def _ped_miss_cap(t):
            if (C.OPTS["ped_blind_hold"] and t.confirmed and getattr(t, "seen_in_corridor", False)
                    and getattr(t, "last_seen_Z", 99.0) < 7.8 and t.Z < 10 and abs(t.Y) < C.CORRIDOR_HALF + 0.5):
                if fsd:
                    ls_y = float(getattr(t, "last_seen_Y", 0.0))
                    ls_dy = float(getattr(t, "last_seen_dY", 0.0))
                    if abs(ls_y) >= 0.60 and (ls_y * ls_dy > 0.0) and abs(ls_dy) >= 0.55:
                        rem_y = max(0.0, C.CORRIDOR_HALF + 0.90 - abs(ls_y))
                        t_clr = rem_y / max(0.70, min(2.0, abs(ls_dy))) + 0.35
                        return min(28, max(10, int(round(t_clr / max(dt, 1e-3)))))
                    if abs(ls_dy) >= 0.75:
                        return 36
                    return 50
                return 60
            if t.confirmed and keep(t) and abs(getattr(t, "last_seen_Y", 9.0)) < 4.5:
                return 18
            if t.confirmed and t.Z < (16.0 if fsd else 14.0) and abs(getattr(t, "last_seen_Y", 9.0)) < C.CORRIDOR_HALF + (0.65 if fsd else 0.5):
                return 16 if fsd else 12
            return 6
        self.tracks = [t for t in self.tracks if t.misses <= _ped_miss_cap(t)]

    def confirmed(self):
        return [t for t in self.tracks if t.confirmed]
