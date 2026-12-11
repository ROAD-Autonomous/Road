"""R14 junction driving (OPTS["junction"], CARLA rows; sim default OFF: the sim road has no junctions).

Inside an intersection the lane markings end, and the nearest strong edge is often a curb or the sidewalk border
(CARLA R13 route_ppt t 28-36 s: the fit locked onto the curb with conf 1.00, est -9.1 m). The lane fit is therefore not
used for steering while the bus is in a junction. Instead:
- nav turn hint (turn-by-turn navigation, the same kind of hint as "next stop in N m"): kind in {"left", "right",
  "straight"} and d_m = distance from the bus front to where the route starts to turn. No map, no GT pose.
- dead-reckoned heading (speed + steering command, the planner's odometry).
States: LANE (normal) -> HOLD (entry heading held; entered when the hint is near and the lane fit is not valid, or the
hint distance has run out) -> TURN (constant curvature 1/R_TURN toward the hint side once the rear axle reaches the
turn start, until the heading has changed by TURN_DEG) -> REACQ (heading held on the new road until the lane fit is
valid for REACQ_N frames) -> LANE.
A lane fit is valid when both lines (or one line, conf >= 0.5) are found, the centre offset at X 8 m is within
VALID_Y m, and the centre heading at X 8 m is within VALID_SLOPE (rad) of the bus axis."""
import math
import numpy as np
from .. import config as C

R_TURN = {"left": 17.0, "right": 13.0}   # m, assumed junction turn radius by side (the hint has no radius). Right-hand
                         # traffic: a left turn crosses the junction on a wider arc. Town10 lane-graph routes
                         # (road_bus_app 9-stop loop + route_ppt, eval/carla_route.route_turns): left R 14.9-20.0 m (8 turns),
                         # right R 11.4-15.1 m (7 turns, one 45 deg kink excluded)
TURN_DEG = 90.0          # deg, heading change of a left / right turn hint
K_PSI = 1.2              # 1/m curvature per rad of heading error (heading hold)
ENTER_M = 40.0           # hint distance below which an invalid lane fit switches to HOLD (R13: the fit locked onto the
                         #   curb ~40 m before the turn start, at the junction mouth)
VALID_Y, VALID_SLOPE = 1.5, 0.25
REACQ_N = 5              # frames of valid lane fit to leave the junction
REACQ_Y, REACQ_SLOPE = 2.5, 0.35   # after a turn the bus may be off the new lane centre: a wider validity window
V_HOLD = 5.0             # m/s, straight through a junction without lane markings
HOLD_MAX_M = 40.0        # m, a HOLD / REACQ longer than this gives the lane fit back (no junction found)


def v_turn(kind):
    return math.sqrt(1.2 * R_TURN[kind])   # m/s, A_LAT 1.2 m/s^2 on the turn arc

def lane_valid(center, conf, ymax=VALID_Y, smax=VALID_SLOPE):
    if center is None or conf < 0.5:
        return False
    y8 = float(np.polyval(center, 8.0))
    slope = float(np.polyval(np.polyder(center), 8.0))
    return abs(y8) <= ymax and abs(slope) <= smax


ROAD_TOL = math.radians(3.0)     # R14-6: a lane-fit road heading within 3 deg of the remembered one updates it
ROAD_DIV = math.radians(6.0)     # R14-6: within ENTER_M of a turn, a fit whose road heading is > 6 deg off is not valid
ROAD_KEEP_M, ROAD_REINIT_N, ROAD_ALPHA = 30.0, 20, 0.1
K_TURN = 1.5                     # R15: 1/m curvature per rad of heading error against the arc's heading reference
TURN_LEAD_S = 0.3                # R15: s, the arc starts this much driving time early (steering lag)
HOLD_LC_FIT = True               # R15: in HOLD a lane change steers on the shifted lane fit (False: odometry heading only)
ROAD_FREEZE = False              # R15 experiment: freeze the road-heading memory within ENTER_M of a turn
TURN_FROM_START = True           # R15: psi0 of the arc = odometry yaw at the arc start (not the remembered road heading)
K_LAT, C_NEAR = 0.03, 6.0      # R15: HOLD lateral correction, 1/m^2 on the lane-centre offset at X 6 m
EXIT_DONE, EXIT_N, EXIT_TOL = 0.6, 3, math.radians(10.0)   # R15: exit-lane reacquisition during the turn
YAW_EXIT = 0.8                   # R16: a TURN ends (lane seen / hint moved on) only at >= 80 % of the nav yaw
PAIR_W, POST_M, POST_N = (2.8, 3.9), 30.0, 3   # R16 post_turn_w: lane width m, probation m after a turn, frames
PATH_DS, PATH_TAIL = 0.25, 20.0  # m path spacing, straight tail after the last arc
LD_S = 0.8                       # R22: pure-pursuit lookahead = LD_S*v + 3 m (4-8 m)
CHAIN_DELAY_M = 3.0              # R22: arc 2 placed this much later: pure pursuit (lookahead ~6 m) starts turning early
                                 #   and cuts the corner (route9 replay 221->258.9, carla plant: delay 0/2/4 m -> right turn
                                 #   max |lat| 2.83/1.83/1.47 m)
CHAIN_M = 20.0                   # R22: a next-turn hint arriving in TURN within this distance joins the path (CARLA R22 route9:
                                 #   10.5 m; replay route9 221->258.9: 10.9 m). Further away the lane is reacquired between turns
EXIT_Y = 1.5                     # R16: m, |exit-lane centre at X C_NEAR|: a fit beside the bus is not its lane (route9
#   replay curb, turn 313.9: the curb fit 4 m right read y8 -2.3 on the arc's curvature, valid in REACQ_Y -> LANE -> off)


class Junction:
    def __init__(self):
        self.state, self.psi0, self.psi_tgt, self.kind, self.odo0, self.n_ok = "LANE", 0.0, 0.0, None, 0.0, 0
        self.road_psi, self.road_odo, self.road_rej = None, -1e9, 0
        self.d_prev, self.used, self.geo, self.v_last, self.odo_prev = None, False, None, 0.0, None
        self.px, self.py, self.pp_odo, self.path = 0.0, 0.0, None, None
        self.chain_path = False         # R22 (CARLA_OPTS chain_path): a geo TURN tracks one odometry-frame path (pure pursuit)

    def _road(self, center, conf, psi, odo, reinit=True, learn=True):
        """R14-6 road-heading memory (CARLA R14 route_ppt: HOLD kept the heading of the moment it was entered).
        Road heading of a lane fit = dead-reckoned psi + atan(centre slope at X 8 m); it updates the memory only when it
        agrees with it (a turn-lane arrow or a splitting line bends the fit: rejected); ROAD_REINIT_N rejected frames in
        a row (a real curve) re-initialise it. Returns the fit's road heading or None. learn=False (R15, near a turn
        hint with geometry): an agreeing fit only keeps the memory fresh; the heading is frozen, because the fit bends
        a little more each frame toward the junction and the EMA follows it (route9 replay: 2.5-6 deg at the arc start)."""
        if center is None or conf < 0.5 or abs(float(np.polyval(center, 8.0))) > REACQ_Y:
            return None
        h = psi + math.atan(float(np.polyval(np.polyder(center), 8.0)))
        fresh = self.road_psi is not None and odo - self.road_odo <= ROAD_KEEP_M
        if not fresh or (reinit and self.road_rej >= ROAD_REINIT_N):
            self.road_psi, self.road_odo, self.road_rej = h, odo, 0
        elif not learn:
            if abs(_wrap(h - self.road_psi)) <= ROAD_DIV:
                self.road_odo = odo
        elif abs(_wrap(h - self.road_psi)) <= ROAD_TOL:
            self.road_psi, self.road_odo, self.road_rej = self.road_psi + ROAD_ALPHA * _wrap(h - self.road_psi), odo, 0
        else:
            self.road_rej += 1
        return h

    def road_heading(self, psi, odo):
        return self.road_psi if self.road_psi is not None and odo - self.road_odo <= ROAD_KEEP_M else psi

    def update(self, hint, center, conf, psi, odo, lc=False, lc_dpsi=0.0, pair_w=None, check_w=False):
        """hint: None or dict(kind, d_m). psi: dead-reckoned heading (rad, left +). Returns (curvature or None, v cap or
        None). None curvature = steer on the lane fit as usual. lc: a nav lane change is shifting the lane centre (R15:
        its fit heading is not the road's: no road-memory update and no bent-fit test). lc_dpsi: the lane change's path
        heading relative to the road (LaneChange.heading_offset); HOLD holds road heading + lc_dpsi, so a lane change
        whose lane fit is lost is still driven by odometry (CARLA R15). pair_w / check_w (R16, CARLA_OPTS post_turn_w):
        the lane fit's two-line width at X 8 m (None = one line); after a turn a fit leaves the junction only when the
        width is a lane's (PAIR_W), and in LANE for POST_M after the turn a fit that is not (or lies beside the bus) for
        POST_N frames sends the junction back to REACQ on the nav heading (CARLA R16 route_ppt t 31-36 s: the curb's
        white line + the sidewalk edge, the bus drove to the curb and stopped on an occlusion at 2.99 m)."""
        ok = lane_valid(center, conf)
        d = None if hint is None else float(hint["d_m"])
        self.v_last = (odo - self.odo_prev) / C.DT if getattr(self, "odo_prev", None) is not None else 0.0
        self.odo_prev = odo
        ds = 0.0 if self.pp_odo is None else odo - self.pp_odo    # R22: dead-reckoned rear-axle pose (odometry frame)
        self.pp_odo = odo
        self.px += ds * math.cos(psi); self.py += ds * math.sin(psi)
        new = d is not None and self.d_prev is not None and d > self.d_prev + 5.0
        if d is not None and (self.d_prev is None or d > self.d_prev + 5.0):
            self.used = False                                   # R15: a new hint (the next turn)
        if (new and self.state == "TURN" and self.path is not None and _geo(hint) is not None and d <= CHAIN_M
                and not getattr(self, "chained", False)):       # R22: the next turn is appended to the path; it does
            self._append_turn(_geo(hint), d)                    #   not end turn 1 (CARLA R17-R22 route9 t 104-118)
            self.used, self.chained, new = True, True, False
        if new and self.state == "TURN" and self.path is None and (self.geo is None or (odo - self.odo_t >= self.geo[1] and self._yaw_done(psi))):   # R15 (CARLA R15 route9 t 18.5-33 s): the hint moved on
            self.state, self.n_ok, self.odo0 = "REACQ", 0, odo  #   to the next turn while TURN kept steering -> the turn
            self.psi_tgt = psi if self.geo is None else self.psi_tgt   # is over; hold the heading, find the lanes
        self.d_prev = d
        w_ok = not check_w or (pair_w is not None and PAIR_W[0] <= pair_w <= PAIR_W[1])
        if self.state == "LANE" and check_w and odo - getattr(self, "exit_odo", -1e9) <= POST_M:
            bad = not w_ok or not lane_valid(center, conf)      # R16: post-turn probation
            self.n_post = getattr(self, "n_post", 0) + 1 if bad else 0
            if self.n_post >= POST_N:
                self.state, self.n_ok, self.odo0, self.n_post = "REACQ", 0, odo, 0
                self.psi_tgt = self.road_heading(psi, odo)      # the nav heading of the exit road
        if self.state == "LANE" and self.used:
            d = None                                            # R15: this turn is driven already (early exit to LANE)
        if self.state == "LANE":
            h = None if lc else self._road(center, conf, psi, odo, learn=not (
                ROAD_FREEZE and d is not None and d <= ENTER_M and hint.get("deg") is not None))
            if (ok and d is not None and d <= ENTER_M and h is not None and self.road_psi is not None
                    and abs(_wrap(h - self.road_psi)) > ROAD_DIV):
                ok = False                                      # near a turn the fit bends away from the road: not valid
        if self.state == "LANE":
            if d is not None and (d <= 0.0 or (d <= ENTER_M and not ok)):
                self.state, self.kind, self.odo0, self.n_ok = "HOLD", hint["kind"], odo, 0
                self.psi0 = self.psi_tgt = self.road_heading(psi, odo)   # R14-6: the road's heading, not the bus's
                self.geo = _geo(hint)                           # R15: (signed turn angle rad, arc length m) or None
            else:
                return None, None
        if self.state == "HOLD" and self.geo is not None:     # R15: the same bent-fit test as in LANE, and no
            hh = None if lc else self._road(center, conf, psi, odo, reinit=False, learn=False)   # re-initialisation of the road memory in HOLD
            if ok and hh is not None and abs(_wrap(hh - self.road_heading(psi, odo))) > ROAD_DIV:
                ok = False
        if self.state == "HOLD":
            self.n_ok = self.n_ok + 1 if ok else 0
            if d is not None and d > 10.0 and self.n_ok >= REACQ_N:   # a brief bad fit before the junction: back to lanes
                self.state = "LANE"
                return None, None
            geo = getattr(self, "geo", None)
            lead = TURN_LEAD_S * self.v_last if geo is not None else 0.0   # R15: start the arc one steering lag early
            if self.kind in ("left", "right") and d is not None and d <= -C.CAM_FWD + lead:   # rear axle at the turn start
                self.state, self.odo_t, self.used = "TURN", odo, True
                self.path, self.chained, y0 = None, False, getattr(self, "y_hold", 0.0)
                self.y_hold = 0.0
                if geo is not None and self.chain_path:              # R22: arc from the pre-turn road heading (HOLD psi0)
                    self._start_path(geo, self.psi0, max(d + C.CAM_FWD, 0.0), y0)
                if geo is not None and TURN_FROM_START:          # R15 (CARLA R15): the turn = accumulated odometry yaw
                    self.psi0 = psi                              #   from the arc start reaching the nav angle
                self.psi_tgt = self.psi0 + (geo[0] if geo is not None else
                                            math.radians(TURN_DEG) * (1 if self.kind == "left" else -1))
            elif self.kind == "straight" or self.kind is None:
                if d is None or d < -10.0:
                    self.state, self.used = "REACQ", True
            elif geo is not None:                               # R15: before the arc, a fit that agrees with the
                h = hh                                          #   remembered road heading still steers (lateral)
                if lc and center is not None and conf >= 0.5 and HOLD_LC_FIT:   # a nav lane change in progress: it steers
                    return None, math.sqrt(1.2 * abs(geo[1] / geo[0]))
                if h is not None and abs(_wrap(h - self.road_heading(psi, odo))) <= ROAD_DIV:
                    y6 = float(np.polyval(center, C_NEAR))       # near offset only: the far fit bends into the junction
                    if abs(y6) <= REACQ_Y:
                        self.y_hold = y6                         # R22: the lane centre offset seeds the path start
                        return (K_PSI * _wrap(self.psi_tgt + lc_dpsi - psi) + K_LAT * y6,
                                math.sqrt(1.2 * abs(geo[1] / geo[0])))
        if self.state == "TURN" and self.path is not None:
            return self._turn_path(psi, odo)
        if self.state == "TURN" and getattr(self, "geo", None) is not None:
            return self._turn_closed(center, conf, psi, odo, w_ok)
        if self.state == "TURN":
            sgn = 1.0 if self.kind == "left" else -1.0
            self.n_ok = self.n_ok + 1 if ok else 0
            done = abs(_wrap(psi - self.psi0)) / math.radians(TURN_DEG)
            if done >= 0.6 and self.n_ok >= 3:                  # the new road's lane lines are found: follow them
                self.state, self.road_psi = "LANE", None
                return None, None
            if sgn * (self.psi_tgt - psi) <= math.radians(5.0):
                self.state, self.n_ok, self.odo0 = "REACQ", 0, odo
                self.road_psi = None                            # the old road's heading is no longer the road
            else:
                return sgn / R_TURN[self.kind], v_turn(self.kind)
        if self.state == "REACQ" and self.geo is not None and not self.used and d is not None and d <= ENTER_M:
            self.state, self.kind, self.odo0, self.n_ok = "HOLD", hint["kind"], odo, 0   # R15: the next turn comes
            self.psi0, self.geo = self.psi_tgt, _geo(hint)                                 #   before the lanes do:
            return -K_PSI * _wrap(psi - self.psi_tgt), V_HOLD                              #   keep the held heading
        if self.state == "REACQ":
            self.n_ok = self.n_ok + 1 if lane_valid(center, conf, REACQ_Y, REACQ_SLOPE) and w_ok else 0
            aligned = lane_valid(center, conf, float("inf"), REACQ_SLOPE) and w_ok
            if aligned:                                         # the new road's lines give its direction: hold that heading
                self.psi_tgt = psi + math.atan(float(np.polyval(np.polyder(center), 8.0)))   # (the turn angle is assumed)
            self.n_al = getattr(self, "n_al", 0) + 1 if aligned else 0
            if self.n_ok >= REACQ_N or self.n_al >= 4 * REACQ_N or odo - self.odo0 > HOLD_MAX_M:
                self.state, self.exit_odo = "LANE", odo
                return None, None
        if self.state == "HOLD" and odo - self.odo0 > HOLD_MAX_M and (d is None or d > 0):
            self.state = "LANE"
            return None, None
        tgt = self.psi_tgt + (lc_dpsi if self.state == "HOLD" else 0.0)
        return -K_PSI * _wrap(psi - tgt), (v_turn(self.kind) if self.state == "HOLD" and self.kind in ("left", "right") else V_HOLD)


    def _start_path(self, geo, psi_road, pre=0.0, y0=0.0):
        """R22: one path in the odometry frame from the rear axle: turn arc (theta, L) from the road heading, then a
        straight tail. A second hint appends straight gap + arc 2 (_append_turn). TURN ends at the path end."""
        self.path = np.array([[self.px - y0 * math.sin(psi_road), self.py + y0 * math.cos(psi_road), psi_road, 0.0]])
        self._extend_line(pre)                                  # rear axle to the turn start (TURN_LEAD_S early)
        self._extend_arc(*geo)
        self.path_end = self.path[-1, 3]
        self.psi_tgt = self.path[-1, 2]
        self._extend_line(PATH_TAIL)
        self.pi, self.r_min = 0, geo[1] / max(abs(geo[0]), 1e-3)

    def _extend_arc(self, theta, L):
        x, y, h, s = self.path[-1]
        n = max(int(L / PATH_DS), 1)
        k = theta / L
        pts = []
        for i in range(1, n + 1):
            si = i * L / n
            hi = h + k * si
            if abs(k) > 1e-6:
                xi, yi = x + (math.sin(hi) - math.sin(h)) / k, y - (math.cos(hi) - math.cos(h)) / k
            else:
                xi, yi = x + si * math.cos(h), y + si * math.sin(h)
            pts.append((xi, yi, hi, s + si))
        self.path = np.vstack([self.path, pts])

    def _extend_line(self, L):
        if L <= 0:
            return
        x, y, h, s = self.path[-1]
        n = max(int(L / PATH_DS), 1)
        pts = [(x + i * L / n * math.cos(h), y + i * L / n * math.sin(h), h, s + i * L / n) for i in range(1, n + 1)]
        self.path = np.vstack([self.path, pts])

    def _append_turn(self, geo, d):
        """Arc 2 starts where the rear axle reaches the next turn start: path s now + d + CAM_FWD (not before arc 1 ends)."""
        s_now = self.path[self.pi, 3]
        s2 = max(s_now + d + C.CAM_FWD + CHAIN_DELAY_M, self.path_end)
        self.path = self.path[self.path[:, 3] <= self.path_end + 1e-6]
        self._extend_line(s2 - self.path_end)
        self._extend_arc(*geo)
        self.path_end = self.path[-1, 3]
        self.psi_tgt = self.path[-1, 2]
        self._extend_line(PATH_TAIL)
        self.r_min = min(self.r_min, geo[1] / max(abs(geo[0]), 1e-3))

    def _turn_path(self, psi, odo):
        P = self.path
        j1 = min(self.pi + 80, len(P))
        dd = (P[self.pi:j1, 0] - self.px) ** 2 + (P[self.pi:j1, 1] - self.py) ** 2
        self.pi += int(np.argmin(dd))
        if P[self.pi, 3] >= self.path_end:                    # path end reached: hold its heading, find the lanes
            self.state, self.n_ok, self.odo0, self.exit_odo = "REACQ", 0, odo, odo
            self.road_psi, self.road_odo, self.road_rej = self.psi_tgt, odo, 0
            self.path = None
            return -K_PSI * _wrap(psi - self.psi_tgt), V_HOLD
        ld = float(np.clip(LD_S * self.v_last + 3.0, 4.0, 8.0))
        j = min(self.pi + int(ld / PATH_DS), len(P) - 1)
        dx, dy = P[j, 0] - self.px, P[j, 1] - self.py
        yv = -dx * math.sin(psi) + dy * math.cos(psi)
        l2 = max(dx * dx + dy * dy, 1.0)
        return 2.0 * yv / l2, math.sqrt(1.2 * self.r_min)

    def _yaw_done(self, psi):
        """R16: the accumulated odometry yaw since the arc start is >= YAW_EXIT of the nav angle."""
        theta = self.geo[0]
        return abs(theta) < 1e-3 or _wrap(psi - self.psi0) / theta >= YAW_EXIT

    def _turn_closed(self, center, conf, psi, odo, w_ok=True):
        """R15 closed-loop turn: heading reference psi_ref(s) = psi0 + theta * min(s / L, 1) over the hint's arc (theta,
        L from the route polyline, like the turn hint itself), s = odometry distance since the arc start; curvature =
        theta / L feed-forward + K_TURN * (psi_ref - psi) on the dead-reckoned yaw. Exit: the exit lane is seen (valid in
        the REACQ window and its road heading psi + atan(slope) within EXIT_TOL of the target) for EXIT_N frames once
        EXIT_DONE of the arc is driven -> LANE; or the arc is done and the heading is within 5 deg -> REACQ."""
        theta, L = self.geo
        f = min(max((odo - self.odo_t) / L, 0.0), 1.0)
        psi_ref = self.psi0 + theta * f
        seen, h = False, None
        if center is not None and conf >= 0.5 and lane_valid(center, conf, REACQ_Y, REACQ_SLOPE):
            h = psi + math.atan(float(np.polyval(np.polyder(center), 8.0)))
            seen = abs(_wrap(h - self.psi_tgt)) <= EXIT_TOL and abs(float(np.polyval(center, C_NEAR))) <= EXIT_Y and w_ok
        self.n_ok = self.n_ok + 1 if seen else 0
        if f >= EXIT_DONE and self.n_ok >= EXIT_N and self._yaw_done(psi):
            self.state, self.exit_odo = "LANE", odo             # R16: road heading = the nav heading (CARLA R16 route9
            self.road_psi, self.road_odo, self.road_rej = self.psi_tgt, odo, 0   # t 25: the fit's h -74 deg at -79 deg
            #   odometry, nav -89.4; the next HOLD held -74 and drove into the oncoming lane)
            return None, None
        sgn = 1.0 if theta > 0 else -1.0
        if (f >= 1.0 and sgn * _wrap(self.psi_tgt - psi) <= math.radians(5.0)) or odo - self.odo_t > 2.0 * L + 10.0:
            self.state, self.n_ok, self.odo0, self.exit_odo = "REACQ", 0, odo, odo
            self.road_psi, self.road_odo, self.road_rej = self.psi_tgt, odo, 0
            return -K_PSI * _wrap(psi - self.psi_tgt), V_HOLD
        kff = theta / L if f < 1.0 else 0.0
        R = L / max(abs(theta), 1e-3)
        return kff + K_TURN * _wrap(psi_ref - psi), math.sqrt(1.2 * R)


def _geo(hint):
    if hint is None or hint.get("deg") is None or not hint.get("len_m"):
        return None
    th = math.radians(float(hint["deg"])) * (1.0 if hint["kind"] == "left" else -1.0)
    return th, max(float(hint["len_m"]), 3.0)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def path_center(kappa):
    """Camera-frame centre polynomial of the arc the bus drives at curvature kappa (rear axle at the origin, camera
    C.CAM_FWD ahead): Y = kappa/2 (X + CAM_FWD)^2. Used as the perception ROI centre while the lane fit is ignored."""
    f = C.CAM_FWD
    return np.array([kappa / 2, kappa * f, kappa * f * f / 2])
