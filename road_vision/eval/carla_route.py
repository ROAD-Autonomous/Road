"""R13 route_ppt: the Town10 4-stop outer loop (carla_bridge/route_ppt.json, copied from road_bus_app_4stop/config.json)
and the bus-stop logic for CARLA. CARLA 미검증 (written without a CARLA server; tested with tests/fake_carla.py).

Stop logic (StopManager):
- Navigation hint only: "next stop is about N m ahead" = route s of the stop minus an ODOMETRY estimate of the bus
  front's route s (handover s + integral of v dt). No GT pose is used for control; GT is only used for scoring.
- The exact stop position must come from vision: a ShelterDetector returns the distance to the stop point. There is
  no tuned detector yet (no CARLA frames of BP_BusStop / SM_BusStop): the default detector returns None, and the safe
  fallback creeps and stops at the hint position, flagged vision=False in the result JSON.
- Raw frames are dumped for the last DUMP_M metres before each stop (with the GT distance to the stop as the label) so
  a laptop run produces detector training / tuning data."""
import json, math, os
import numpy as np

ROUTE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "carla_bridge", "route_ppt.json")
ROUTE9_PATH = os.path.join(os.path.dirname(ROUTE_PATH), "route9.json")   # R14: 9-stop loop (road_bus_app/config.json)
STOP_ORDER = ["stop2", "stop3", "stop4", "stop1"]   # start at stop1 (BusStop5), one lap, the last stop is stop1 again

def load_ppt(path=ROUTE_PATH):
    d = json.load(open(path, encoding="utf-8"))
    return np.asarray(d["points"], float), {s["id"]: s for s in d["stops"]}, float(d["dwell_s"])

def stop_order(path=ROUTE_PATH):
    """Stop visiting order of a route file (start stop = lap end, listed last). route_ppt.json: STOP_ORDER."""
    return list(json.load(open(path, encoding="utf-8")).get("stop_order", STOP_ORDER))

def choose_y_sign(cmap, carla, pts, step=10, max_err=2.0):
    """The source points are Town10HD.xodr lane centres; CARLA world y may be the negated OpenDRIVE y. Project every
    `step`-th point (with y and with -y) onto the nearest Driving lane and keep the sign with the smaller median
    distance. Returns (sign, {+1: median m, -1: median m}); raises if neither fits within max_err."""
    err = {}
    for sgn in (1, -1):
        ds = []
        for x, y in pts[::step]:
            w = cmap.get_waypoint(carla.Location(x=float(x), y=float(sgn * y), z=0.0), project_to_road=True,
                                  lane_type=carla.LaneType.Driving)
            ds.append(float("inf") if w is None else math.hypot(w.transform.location.x - x, w.transform.location.y - sgn * y))
        err[sgn] = float(np.median(ds))
    sgn = min(err, key=err.get)
    if err[sgn] > max_err:
        raise RuntimeError(f"route_ppt does not fit the map lanes: median {err} m (max {max_err})")
    return sgn, err

def check_direction(cmap, carla, route_pts, step=10, max_deg=30.0):
    """The route order must follow the lane direction: median |route yaw - lane yaw| < max_deg."""
    diffs = []
    for x, y, yaw in route_pts[::step]:
        w = cmap.get_waypoint(carla.Location(x=float(x), y=float(y), z=0.0), project_to_road=True, lane_type=carla.LaneType.Driving)
        if w is not None:
            diffs.append(abs((yaw - w.transform.rotation.yaw + 180.0) % 360.0 - 180.0))
    med = float(np.median(diffs)) if diffs else float("inf")
    if med > max_deg:
        raise RuntimeError(f"route_ppt runs against the lane direction: median yaw difference {med:.0f} deg")
    return med

def loop_points(pts, sgn, lead_m, laps=1):
    """CARLA-frame (x, y, yaw_deg) points: the closed loop rotated to begin lead_m before point 0 (stop1), `laps` full
    laps, then back to point 0 again. yaw = atan2 of the polyline (CARLA's left-handed frame uses the same formula)."""
    laps = max(1, int(laps))
    p = np.c_[pts[:, 0], sgn * pts[:, 1]]
    closed = np.hypot(*(p[0] - p[-1])) < 0.5
    if closed:                                           # closed loop: drop the duplicated end point, wrap the lead-in
        p = p[:-1]
        seg = np.hypot(*np.diff(np.r_[p, p[:1]], axis=0).T)
        n_lead, acc = 0, 0.0
        while acc < lead_m and n_lead < len(p) - 1:
            n_lead += 1; acc += seg[-n_lead]
        body = np.tile(p, (laps, 1)) if laps > 1 else p
        q = np.r_[p[len(p) - n_lead:], body, p[:1]]
    else:                                                # open line (tests): straight 1 m lead-in along the first heading
        u = (p[1] - p[0]) / np.hypot(*(p[1] - p[0]))
        n_lead = int(math.ceil(lead_m))
        q = np.r_[[p[0] - u * k for k in range(n_lead, 0, -1)], p]
    dq = np.diff(q, axis=0); dq = np.r_[dq, dq[-1:]]
    yaw = np.degrees(np.arctan2(dq[:, 1], dq[:, 0]))
    return [(float(a), float(b), float(c)) for (a, b), c in zip(q, yaw)], n_lead

def stop_route_s(route, stops, sgn, n_lead, order=None, laps=1):
    """Route s of each stop in `order` (default STOP_ORDER; the last one is the start stop = the lap end). Supports
    multi-lap continuous loops (`laps >= 1`): each lap projects forward from the previous stop along the route."""
    order = order or STOP_ORDER
    laps = max(1, int(laps))
    out, i0 = [], int(n_lead)
    for lap in range(laps):
        for idx_s, sid in enumerate(order):
            is_final = (lap == laps - 1 and idx_s == len(order) - 1)
            label_id = sid if lap == 0 else f"lap{lap + 1}_{sid}"
            if is_final:
                out.append((label_id, float(route.s[-1])))
                continue
            x, y = stops[sid]["position"]
            # On lap start wrap-around (stop1 -> next lap), advance at least 5 pts so we don't match the start index again
            i_search = i0 + (5 if idx_s == len(order) - 1 else 0)
            i_search = min(i_search, len(route.x) - 1)
            d = np.hypot(route.x[i_search:] - x, route.y[i_search:] - sgn * y)
            near = np.flatnonzero(d < NEAR_M)
            if near.size:
                j = int(near[0]); j += int(np.argmin(d[j: j + 40]))
            else:
                j = int(np.argmin(d))
            i0 = i_search + j
            out.append((label_id, float(route.s[i0])))
    return out

NEAR_M = 5.0

class ShelterDetector:
    """Interface for the vision stop-position detector (OpenCV or learned). detect(bgr) returns None or
    dict(dist_m=<camera-frame distance along the road to the stop point, m>, conf=<0..1>, box=(x, y, w, h) or None).
    This base class is the untuned stub: it never detects, so StopManager uses its flagged fallback."""
    name = "none (untuned stub)"
    def detect(self, bgr):
        return None

class StopManager:
    """Approach / stop / dwell / depart for the route stops. step() returns an acceleration CAP (m/s^2) or None."""
    DUMP_M, APPROACH_M, CREEP_M = 60.0, 58.0, 3.0
    V_APPROACH, V_CREEP, A_COMF = 6.8, 1.8, 1.35
    DET_GATE_HI = 2.5          # upper gate vs odometry hint (turns only shorten s_est, never lengthen it)
    RIGHT_GATE_HI = 2.0        # right-curb camera (0.70 m MAE) rejects >+2.0 m overshoot pulls
    ODO_DRIFT_FRAC = 0.032     # physical odometry drift bound (~3.2% of leg distance since previous stop)
    STOP_TOL_M = 0.55
    V_STOPPING = 0.25      # R15: m/s, below this the final -v^2/2d decel is not applied (creep instead)

    def __init__(self, stops_s, s_front0, dwell_s, detector=None, cam_fwd_front=0.0,
                 wheelbase=6.0, l_cam=0.0, l_cg=0.0, right_detector=None, hint_bias_fn=None):
        self.stops = list(stops_s); self.k = 0; self.s_est = float(s_front0); self.dwell_s = float(dwell_s)
        self.det = detector or ShelterDetector(); self.right_det = right_detector
        self.hint_bias_fn = hint_bias_fn
        self.state = "DRIVE"; self.t_still = 0.0; self.d_vis = None
        self.records = []; self.cur = None
        self._vis_hist = []
        self._rvis_hist = []
        self.last_front_det = None
        self.last_right_det = None
        self._a_prev = None
        self._final_braking = False
        self.wheelbase = float(wheelbase); self.l_cam = float(l_cam); self.l_cg = float(l_cg)

    @property
    def done(self):
        return self.k >= len(self.stops)

    def hint(self):
        return None if self.done else self.stops[self.k][1] - self.s_est

    def in_dump_window(self):
        h = self.hint()
        return h is not None and -2.0 < h < self.DUMP_M and self.state in ("DRIVE", "APPROACH")

    def _smooth_cap(self, a_raw, dt, final_stop=False):
        """Rate-limit StopManager accel transitions to prevent PhysX low-speed jerk spikes."""
        if self._a_prev is None or final_stop:
            self._a_prev = float(a_raw)
            return float(a_raw)
        max_up = 2.8 * dt
        max_dn = 4.5 * dt
        a = float(np.clip(a_raw, self._a_prev - max_dn, self._a_prev + max_up))
        self._a_prev = a
        return a

    def step(self, bgr, v, dt, t, may_stop=True, steer=0.0, right_bgr=None, depart_veto=False):
        """may_stop (R16): the planner's lane check passes (Planner.stop_lane_ok). Without it the bus creeps past the stop
        at V_CREEP instead of stopping, and a stop passed by more than CREEP_M is skipped.
        depart_veto: pure camera vision veto (e.g., RIGHT-DOOR boarding pax or LEFT-SIDE passing car)."""
        v_s = float(v)
        if self.l_cam > 0.0 and self.wheelbase > 0.1 and abs(steer) > 1e-4:
            kap = abs(math.tan(float(steer))) / self.wheelbase
            v_s = v_s * math.sqrt(1.0 + (self.l_cam * kap) ** 2) / math.sqrt(1.0 + (self.l_cg * kap) ** 2)
        ds = v_s * dt
        self.s_est += ds
        self.last_front_det = None
        self.last_right_det = None
        if self.done:
            return None
        if self.d_vis is not None:
            self.d_vis -= ds
        h = self.hint()
        if self.state == "DRIVE" and h < self.APPROACH_M:
            self.state = "APPROACH"; self.cur = dict(id=self.stops[self.k][0], vision=False, right_cam=False, t_approach=round(t, 2))
            self._vis_hist = []
            self._rvis_hist = []
            self._a_prev = None
            self._final_braking = False
        if self.state == "APPROACH":
            prev_stop_s = float(self.stops[self.k - 1][1]) if self.k > 0 else 0.0
            leg_len = max(40.0, float(self.stops[self.k][1]) - prev_stop_s)
            # Tight gate on short legs (rejects stop7's -4.2 m twin shelter); grows proportionally on 250-320 m multi-turn legs
            odo_lo = min(9.5, max(1.6, self.ODO_DRIFT_FRAC * max(0.0, leg_len - 85.0) + 1.4))
            gate_hi = 7.5 if self.hint_bias_fn is not None else self.DET_GATE_HI
            rgate_hi = 6.5 if self.hint_bias_fn is not None else self.RIGHT_GATE_HI
            det = self.det.detect(bgr) if bgr is not None else None
            if det is not None and (h - odo_lo) <= det["dist_m"] <= (h + gate_hi):
                self.last_front_det = det
            if det is not None and v > 0.5 and abs(steer) < 0.22 and (h - odo_lo) <= det["dist_m"] <= (h + gate_hi):
                g_pos = self.s_est + float(det["dist_m"])
                self._vis_hist = (self._vis_hist + [g_pos])[-3:]
                if len(self._vis_hist) == 3 and (max(self._vis_hist) - min(self._vis_hist)) <= 2.5:
                    new_d = float(np.mean(self._vis_hist)) - self.s_est
                    if self.d_vis is not None and abs(new_d - self.d_vis) < 4.0:
                        self.d_vis = 0.6 * self.d_vis + 0.4 * new_d
                    else:
                        self.d_vis = new_d
                    self.cur["vision"] = True
            # Right-curb camera (0.70 m MAE, 99.4% prec) native shelter confirmation & fine stopping alignment
            if self.right_det is not None and right_bgr is not None:
                rdet = self.right_det.detect(right_bgr)
                if rdet is not None and (h - odo_lo) <= rdet["dist_m"] <= (h + rgate_hi):
                    self.last_right_det = rdet
                    if v > 0.25 and abs(steer) < 0.22 and rdet["dist_m"] <= 15.5:
                        g_pos_r = self.s_est + float(rdet["dist_m"])
                        self._rvis_hist = (self._rvis_hist + [g_pos_r])[-3:]
                        if len(self._rvis_hist) >= 2 and (max(self._rvis_hist) - min(self._rvis_hist)) <= 1.6:
                            new_dr = float(np.mean(self._rvis_hist)) - self.s_est
                            new_dr = float(np.clip(new_dr, h - odo_lo, h + (rgate_hi if self.hint_bias_fn is not None else 1.8)))
                            if self.d_vis is not None:
                                self.d_vis = 0.30 * self.d_vis + 0.70 * new_dr
                            else:
                                self.d_vis = new_dr
                            self.cur["vision"] = True
                            self.cur["right_cam"] = True
            d = self.d_vis if self.d_vis is not None else h
            if not may_stop and d <= self.CREEP_M:
                if d < -12.0:
                    self.cur.update(skipped=True, t_skip=round(t, 2))
                    self.records.append(self.cur); self.k += 1; self.state = "DRIVE"; self.d_vis = None; self.cur = None
                    return None
                return float(np.clip(1.5 * (self.V_CREEP - v), -3.0, 1.0))
            if v < 0.14 and d <= self.STOP_TOL_M:
                self.state = "DWELL"; self.t_still = 0.0
                self.cur.update(t_stop=round(t, 2), d_left_m=round(d, 2))
                return -2.0
            if d > self.CREEP_M:
                # Target entering creep zone (d=3.0m) at v<=1.35 m/s via smooth kinetic braking while v>1.8m/s
                v_prof = min(self.V_APPROACH, math.sqrt(1.35 ** 2 + 2.0 * self.A_COMF * (d - self.CREEP_M)))
                a = 1.15 * (v_prof - v)
                if 0.28 <= v <= 1.80 and -1.10 < a < -0.05:
                    a = 0.0
                return float(np.clip(a, -2.0, 0.85))
            else:                                               # true PhysX coast-to-rest profile (zero wheel-lock jerk spikes)
                if (v <= 0.26 and d <= self.STOP_TOL_M - 0.05) or d <= 0.14:
                    a = -0.80                                   # gentle final hold once coasted down to v <= 0.26 m/s!
                else:
                    # Low-speed fuso_rosa rolling drag is ~0.40 m/s^2; target 0.32 m/s^2 + 0.18m lead so stops center ~0.00m at v<=0.25!
                    v_prof = math.sqrt(2.0 * 0.32 * max(d - 0.18, 0.0))
                    a = 0.90 * (v_prof - v)
                    # Only apply real kinetic braking when still in high-speed kinetic regime (v > 1.80) or clear overshoot
                    a_need = (v * v) / (2.0 * max(d - 0.10, 0.22))
                    if v > 1.80 and a_need > 0.80:
                        a = min(a, -min(1.6, a_need))
                    elif 0.26 < v <= 1.80 and a < 0.0:
                        a = -min(1.4, a_need) if (d < 0.95 and a_need > 1.55) else 0.0
                hi_a = 0.65 if (v < 0.30 and d > self.STOP_TOL_M - 0.05) else (0.18 if d < 2.5 else 0.45)
                return float(np.clip(a, -1.6, hi_a))
        if self.state == "DWELL":
            if self.right_det is not None and right_bgr is not None:
                rdet = self.right_det.detect(right_bgr)
                if rdet is not None:
                    self.last_right_det = rdet
            self.t_still += dt
            if self.t_still >= self.dwell_s and (not depart_veto or self.t_still >= self.dwell_s + 6.0):
                if self.cur.get("vision"):
                    self.s_est = float(self.stops[self.k][1])
                if self.hint_bias_fn is not None:
                    self.s_est += float(self.hint_bias_fn(self.k + 1))
                self.cur.update(dwell_s=round(self.t_still, 2), t_depart=round(t, 2))
                self.records.append(self.cur); self.k += 1; self.state = "DRIVE"; self.d_vis = None; self.cur = None
                self._vis_hist = []; self._rvis_hist = []; self._a_prev = None; self._final_braking = False
                return None
            return -2.0
        return None


# ---------------------------------------------------------------- R13-C route_ppt_scen ----------------------------------
def loop_xy(pts, sgn):
    """CARLA-frame (x, y) of the ppt points; a closed loop drops its duplicated end point. Returns (xy, closed)."""
    p = np.c_[pts[:, 0], sgn * pts[:, 1]]
    closed = len(p) > 2 and np.hypot(*(p[0] - p[-1])) < 0.5
    return (p[:-1] if closed else p), closed

def _arc(p, closed):
    seg = np.hypot(*np.diff(np.r_[p, p[:1]] if closed else p, axis=0).T)
    return seg                                           # seg[i] = |p[i+1] - p[i]| (closed: last wraps to p[0])

def window_points(p, closed, i0, length):
    """(x, y, yaw_deg) points from index i0 for `length` m along the ppt polyline (a closed loop wraps; at most one lap)."""
    n, seg = len(p), _arc(p, closed)
    if not closed and i0 + 1 >= n:
        raise RuntimeError("window start at the end of an open ppt line")
    idx, acc, i = [i0], 0.0, i0
    while acc < length:
        if not closed and i + 1 >= n:
            raise RuntimeError(f"ppt line too short: {acc:.0f} of {length:.0f} m from index {i0}")
        if closed and len(idx) > n:
            raise RuntimeError(f"ppt loop ({seg.sum():.0f} m) shorter than the {length:.0f} m window")
        acc += seg[i % n] if closed else seg[i]; i += 1; idx.append(i % n if closed else i)
    q = p[idx]
    dq = np.diff(q, axis=0); dq = np.r_[dq, dq[-1:]]
    yaw = np.degrees(np.arctan2(dq[:, 1], dq[:, 0]))
    return [(float(a), float(b), float(c)) for (a, b), c in zip(q, yaw)]

def _turn(w):
    y = np.unwrap(np.radians([e[2] for e in w]))
    return float(np.abs(np.diff(y)).sum())

def straightest_window(p, closed, length, score_m=None, step=5):
    """Start index (every `step`-th point) of a `length` m window whose metres score_m = (a, b) from the window start
    (where the scenario's actors interact with the bus; default the whole window) have the least total heading change.
    -> (i0, turn rad)."""
    best = None
    for i0 in range(0, len(p), step):
        try:
            w = window_points(p, closed, i0, length)
        except RuntimeError:
            continue
        if score_m is not None:
            d = np.r_[0.0, np.cumsum(np.hypot(*np.diff(np.array([e[:2] for e in w]), axis=0).T))]
            w = w[int(np.searchsorted(d, score_m[0])):int(np.searchsorted(d, score_m[1])) + 1]
        t = _turn(w)
        if best is None or t < best[1]:
            best = (i0, t)
    if best is None:
        raise RuntimeError(f"no {length:.0f} m window on the ppt route")
    return best

def tl_window(world, p, closed, run_in, length, max_d=2.5, max_yaw=30.0):
    """s10 on the ppt route: every real traffic light (CARLA API, found at run time) whose stop waypoint lies on the
    ppt polyline (<= max_d m, heading within max_yaw deg of the route). The window starts run_in m before that stop
    point. Picks the light with the least heading change over the run-in. -> (i0, traffic light actor, info dict)."""
    seg = _arc(p, closed); s = np.r_[0.0, np.cumsum(seg)][:len(p)]
    best = None
    for tl in sorted(world.get_actors().filter("traffic.traffic_light"), key=lambda a: a.id):
        for swp in tl.get_stop_waypoints():
            lx, ly = swp.transform.location.x, swp.transform.location.y
            d = np.hypot(p[:, 0] - lx, p[:, 1] - ly); j = int(np.argmin(d))
            jn = (j + 1) % len(p) if closed else min(j + 1, len(p) - 1)
            ryaw = math.degrees(math.atan2(*(p[jn] - p[j])[::-1])) if jn != j else None
            if d[j] > max_d or ryaw is None or abs((ryaw - swp.transform.rotation.yaw + 180.0) % 360.0 - 180.0) > max_yaw:
                continue
            s_back = s[j] - run_in
            if s_back < 0 and not closed:
                continue
            i0 = int(np.argmin(np.abs(s - (s_back % seg.sum() if closed else s_back))))
            try:
                w = window_points(p, closed, i0, length)
            except RuntimeError:
                continue
            k = int(np.argmin([math.hypot(x - lx, y - ly) for x, y, _ in w]))
            turn = _turn(w[:k + 1])
            if best is None or turn < best[0]:
                best = (turn, i0, tl, dict(tl_id=tl.id, stop_xy=(round(lx, 2), round(ly, 2)), ppt_idx=j, d_m=round(float(d[j]), 2),
                                            run_in_turn_deg=round(math.degrees(turn), 1)))
    if best is None:
        raise RuntimeError("no traffic light stop line on the route_ppt polyline (CARLA API)")
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- R14 nav turn hints ----------------------------------
TURN_KAPPA, TURN_MIN_DEG = 1.0 / 30.0, 45.0   # a route turn: |curvature| > 1/30 m (5 m smoothing), heading change > 45 deg

def route_turns(route, smooth_m=5.0):
    """Turns of a route polyline (CARLA frame, left-handed: a LEFT turn DEcreases yaw) as navigation events:
    [(s_start, s_end, kind 'left'/'right', heading change deg)]. Only the route geometry is used (turn-by-turn nav)."""
    s = np.asarray(route.s, float)
    psi = np.unwrap(np.asarray(route.yaw, float))
    if len(s) < 5:
        return []
    k = np.gradient(psi, s)
    n = max(1, int(round(smooth_m / max(float(np.median(np.diff(s))), 1e-3))))
    k = np.convolve(k, np.ones(n) / n, "same")
    on = np.abs(k) > TURN_KAPPA
    jogs = _lane_jogs(*_route_arrays(route))
    for i0, i1, *_ in jogs:                                        # R16: a lane jog is a lane change, not part of a turn
        on[i0:i1 + 1] = False
    out, i = [], 0
    while i < len(s):
        if not on[i]:
            i += 1; continue
        j = i
        while j + 1 < len(s) and (on[j + 1] or (j + 3 < len(s) and on[j + 3] and np.sign(k[j + 3]) == np.sign(k[i]))):
            j += 1
        dpsi = math.degrees(psi[j] - psi[i])
        if abs(dpsi) >= TURN_MIN_DEG:
            out.append((float(s[i]), float(s[j]), "left" if dpsi < 0 else "right", round(abs(dpsi), 1)))
        i = j + 1
    merged = []                                          # R14: a kink + turn of the same side < MERGE_M apart = one turn
    for t in out:                                        #   (route9 s 606-610 right 45 deg, then 617-635 right 82 deg)
        if merged and t[2] == merged[-1][2] and t[0] - merged[-1][1] < MERGE_M:
            a = merged.pop(); t = (a[0], t[1], t[2], round(a[3] + t[3], 1))
        merged.append(t)
    return [(a, b, kind, _road_deg(s, psi, a, b,
                                   merged[i - 1][1] if i else -1e9, merged[i + 1][0] if i + 1 < len(merged) else 1e9, d, jogs))
            for i, (a, b, kind, d) in enumerate(merged)]

MERGE_M = 10.0
ROAD_WIN = (3.0, 12.0)          # R15: m before / after the turn arc where the entry / exit road heading is read


def _road_deg(s, psi, a, b, prev_end, next_start, fallback, jogs=()):
    """R15: heading change of a turn = exit road heading - entry road heading (medians over ROAD_WIN outside the arc,
    never past the midpoint to the neighbouring turn). The arc's own dpsi misses the curvature ramps the threshold cuts
    off (route9 turn 1: arc 82.6 deg, road to road 89.7 deg)."""
    lo0, lo1 = max(a - ROAD_WIN[1], (prev_end + a) / 2), a - ROAD_WIN[0]
    hi0, hi1 = b + ROAD_WIN[0], min(b + ROAD_WIN[1], (b + next_start) / 2)
    m0, m1 = (s >= lo0) & (s <= lo1), (s >= hi0) & (s <= hi1)
    for _, _, ja, jb, _ in jogs:                         # R16: a lane jog's swing is not the road heading
        m0 &= ~((s >= ja) & (s <= jb)); m1 &= ~((s >= ja) & (s <= jb))
    if m0.sum() < 2 or m1.sum() < 2:
        return fallback
    return round(abs(math.degrees(float(np.median(psi[m1]) - np.median(psi[m0])))), 1)

LC_MAX_M, LC_OFF, LC_END_DEG, LC_EXC_DEG, LC_TURN_GAP = 40.0, (2.5, 4.8), 4.0, 8.0, 1.0
LC_PEAK_DEG, LC_PRE_M, LC_PRE_DEG = 60.0, 2.0, 2.0


def _lane_jogs(s, x, y, yaw):
    """Sideways one-lane jogs of a polyline (CARLA frame, yaw rad unwrapped): [(i_start, i_end, s_a, s_b, lat m)].
    A jog starts on a straight (heading within LC_PRE_DEG over the LC_PRE_M before), swings >= LC_EXC_DEG (<=
    LC_PEAK_DEG) and returns within LC_END_DEG inside LC_MAX_M while moving sideways by one lane (LC_OFF).
    R16: the peak limit was 40 deg and a rejected candidate skipped to its end: route9 s 606-614 (heading
    90 -> 139 -> 93 deg, 3.4 m right: the GlobalRoutePlanner's lane link at the junction entry) counted as part of the
    right turn, and a false candidate from the tail of turn 606 (s 631-650) swallowed the real 3.45 m left change at
    s 646-659 between the back-to-back turns 606 and 668."""
    out, i = [], 0
    while i < len(s) - 2:
        p = int(np.searchsorted(s, s[i] - LC_PRE_M))
        if s[i] - s[0] < LC_PRE_M or np.degrees(np.abs(yaw[p:i + 1] - yaw[i]).max()) > LC_PRE_DEG:
            i += 1
            continue
        hit, j = None, i + 1
        while j < len(s) and s[j] - s[i] <= LC_MAX_M:
            dd = np.degrees(yaw[i:j + 1] - yaw[i])
            if np.abs(dd).max() > LC_PEAK_DEG:
                break
            if s[j] - s[i] >= 6.0 and abs(dd[-1]) < LC_END_DEG and np.abs(dd).max() >= LC_EXC_DEG:
                dx, dy = x[j] - x[i], y[j] - y[i]
                lat = -(-dx * math.sin(yaw[i]) + dy * math.cos(yaw[i]))
                if LC_OFF[0] <= abs(lat) <= LC_OFF[1]:
                    hit = (j, lat)
                    break
            j += 1
        if hit is None:
            i += 1
            continue
        j, lat = hit
        k = np.flatnonzero(np.abs(np.degrees(yaw[i:j + 1] - yaw[i])) > 2.0)
        out.append((i + int(k[0]), i + int(k[-1]), float(s[i + k[0]]), float(s[i + k[-1]]), float(lat)))
        i = j
    return out


def _route_arrays(route):
    s, x, y = (np.asarray(a, float) for a in (route.s, route.x, route.y))
    yaw = np.asarray(route.yaw, float)
    return s, x, y, np.unwrap(np.radians(yaw) if np.abs(yaw).max() > 7.0 else yaw)


def route_lane_changes(route, turns=None):
    """R14-5: lane changes of a route polyline as nav lane guidance: [(s_start, s_end, 'left'/'right', offset m)]
    (see _lane_jogs). Jogs overlapping a turn arc (+-LC_TURN_GAP m) belong to the junction geometry and are dropped.
    CARLA frame (left-handed): left offset = -(-dx sin(yaw) + dy cos(yaw))."""
    turns = route_turns(route) if turns is None else turns
    out = []
    for _, _, a, b, lat in _lane_jogs(*_route_arrays(route)):
        if not any(a < te + LC_TURN_GAP and b > ts - LC_TURN_GAP for ts, te, _, _ in turns):
            out.append((a, b, "left" if lat > 0 else "right", round(lat, 2)))
    return out

LC_DONE_M = 25.0                # R16: m, a lane change is announced so that it is driven >= this far before the next turn


def lc_nav_hints(lcs, turns):
    """R16: lane-change hints as nav guidance: a change the route makes less than LC_DONE_M before a turn start is
    announced from ts - LC_DONE_M (same length), so the bus is in the turn lane before the junction instead of
    changing lanes inside it. route9 s 606.9-614.8: 3.2 m right 2 m before the right turn at 616.9 (the bus cannot
    shift a lane in 8 m; LaneChange's ramp is 12-30 m and the junction TURN ignores the lane target)."""
    out = []
    for a, b, kind, off in lcs:
        ts = min((t for t, *_ in turns if t >= b), default=None)
        a2 = a if ts is None else min(a, ts - LC_DONE_M)
        out.append((a2, a2 + (b - a), kind, off))
    return out


class TurnHints:
    """'turn <kind> in N m' for the next route turn, N from an ODOMETRY estimate of the bus front's route s (handover s
    + integral of v dt), like the stop hint. Returns None beyond LOOK_M or once the bus is END_M past the turn end."""
    LOOK_M, END_M = 60.0, 5.0

    def __init__(self, turns, s_front0, geo=True):
        self.turns, self.s_est, self.k, self.geo = list(turns), float(s_front0), 0, geo

    def step(self, v, dt):
        self.s_est += v * dt
        while self.k < len(self.turns) and self.s_est > self.turns[self.k][1] + self.END_M:
            self.k += 1
        if self.k >= len(self.turns):
            return None
        s0, s1, kind, deg = self.turns[self.k]
        d = s0 - self.s_est
        if d > self.LOOK_M:
            return None
        h = dict(kind=kind, d_m=d)
        if self.geo and isinstance(deg, (int, float)) and kind in ("left", "right"):   # R15: turn geometry from the route polyline
            h.update(deg=float(deg), len_m=float(s1 - s0))                 #   (heading change, arc length) as nav hint
        return h
