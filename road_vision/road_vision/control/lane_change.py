"""R14-5 lane change on a nav lane-change hint (OPTS["lane_change"], CARLA rows with a route; sim default OFF).

CARLA R14 route_ppt / route_ppt_noridge (laptop, 2bb9cfd): the route moves one lane LEFT at route s 141-152 m before
the left turn at s 173 m (Town10 left-turn lane). The bus kept its lane (it only follows lane lines), so GT lat went
-0.1 -> -3.5 m in 13 m (t 13.5-16 s) and the junction turn started from the wrong lane.
Turn-by-turn navigation gives such lane guidance ("keep left") with the turn; here it comes from the route geometry
(eval.carla_route.route_lane_changes): direction + distance only, no map, no GT.
States: IDLE -> SHIFT (the lane-centre target is moved C.LANE_W toward the hint side on a cosine ramp of length
Ls = clip(v * LC_T, LS_MIN, LS_MAX) driven distance; it starts when the hint distance <= Ls / 2 - LEAD_M) -> SETTLE (the
tracked lane priors are dropped so the detector searches both bands around the bus again; while it still returns the
old lane, i.e. a centre about one lane width on the far side, the shift stays applied) -> IDLE."""
import math
import numpy as np
from .. import config as C

LC_T, LS_MIN, LS_MAX = 3.5, 12.0, 30.0    # s, m, m: a 3.5 m cosine shift in 3.5 s peaks at ~1.4 m/s^2 lateral
LEAD_M = 5.0                              # ramp midpoint ~5 m after the route's shift start
NEW_Y = 1.2                               # m, |centre offset at X 8 m| that counts as the new lane
SETTLE_N, RESET_EVERY = 60, 5             # frames
JUMP_M, JUMP_N = 0.8, 20                  # R16: m per frame of lane-fit centre jump at X 8 m rejected during SHIFT, max frames


class LaneChange:
    def __init__(self):
        self.state, self.sgn, self.odo0, self.ls, self.n, self.d_prev = "IDLE", 0.0, 0.0, LS_MIN, 0, None

    def heading_offset(self, odo):
        """R15: heading of the shifted lane-centre path relative to the lane (rad, left +) at odometry odo: the
        derivative of the cosine ramp during SHIFT, 0 otherwise. Junction HOLD adds it to the held road heading when the
        lane fit is lost during a lane change (CARLA R15 route_ppt t 17-23 s: conf 0, HOLD steer 0, the bus kept its lane)."""
        if self.state != "SHIFT":
            return 0.0
        f = min(max((odo - self.odo0) / self.ls, 0.0), 1.0)
        return math.atan(self.sgn * C.LANE_W * 0.5 * math.pi / self.ls * math.sin(math.pi * f))

    def shift(self, odo):
        """R36: commanded lateral shift of the lane-centre target now (m, left +): the cosine ramp in SHIFT, the full lane in
        SETTLE, 0 in IDLE (perception/junction_detect.LcComp)."""
        if self.state == "SHIFT":
            f = min(max((odo - self.odo0) / self.ls, 0.0), 1.0)
            return self.sgn * C.LANE_W * 0.5 * (1.0 - math.cos(math.pi * f))
        return self.sgn * C.LANE_W if self.state == "SETTLE" else 0.0

    def update(self, hint, center, v, odo, hold=False):
        """hint: None or dict(kind 'left'/'right', d_m = bus front -> route shift start). Returns (centre to steer on,
        reset_priors flag). The centre is the lane fit shifted toward the target lane (left +). hold (R15): do not start
        a shift now (the junction is turning or reacquiring the exit lane)."""
        d = None if hint is None else float(hint["d_m"])
        new = d is not None and (self.d_prev is None or d > self.d_prev + 5.0)
        self.d_prev = d
        if self.state == "IDLE":
            if d is None or hint.get("kind") not in ("left", "right"):
                return center, False
            ls = float(np.clip(v * LC_T, LS_MIN, LS_MAX))
            if d > ls / 2 - LEAD_M or d < -ls or hold:         # not yet (or a stale hint far behind; R15 hold: the bus
                return center, False                           #   is still in a junction turn, start after it)
            self.state, self.sgn, self.odo0, self.ls, self.n = "SHIFT", (1.0 if hint["kind"] == "left" else -1.0), odo, ls, 0
            self.pending_new = False
            self.y8_prev, self.n_jump = (None if center is None else float(np.polyval(center, 8.0))), 0
        if self.state == "SHIFT" and center is not None:      # R16 (CARLA R16 route_ppt t 16.5-18 s: est -1.5 -> -5.2 ->
            y8 = float(np.polyval(center, 8.0))               #   -6.9 m in 1 s, then lane_lost): the fit jumped to another
            ref = getattr(self, "y8_prev", None)              #   line pair; a jump is no lane fit (HOLD drives the change)
            dy = 0.0 if ref is None else y8 - ref               #   (a one-lane step toward the target side is the bus
            flip = abs(dy - self.sgn * C.LANE_W) <= 1.0         #   crossing the line: the detector's lane is the new one)
            if ref is not None and abs(dy) > JUMP_M and not flip and self.n_jump < JUMP_N:
                self.n_jump += 1
                center = None
            else:
                self.y8_prev, self.n_jump = y8, 0
        elif self.state != "SHIFT":
            self.y8_prev, self.n_jump = None, 0
        if self.state == "SHIFT":
            f = min((odo - self.odo0) / self.ls, 1.0)
            off = self.sgn * C.LANE_W * 0.5 * (1.0 - math.cos(math.pi * f))
            if f >= 1.0:
                self.state, self.n = "SETTLE", 0
                return (None if center is None else center + np.array([0.0, 0.0, off])), True
            return (None if center is None else center + np.array([0.0, 0.0, off])), False
        if self.state == "SETTLE":
            self.n += 1
            full = self.sgn * C.LANE_W
            if center is None:
                out, reset = None, self.n % RESET_EVERY == 0
            else:
                y8 = float(np.polyval(center, 8.0))
                if abs(y8) <= NEW_Y:                               # the new lane is tracked: done
                    self.state = "IDLE"
                    return center, False
                if abs(y8 + full) <= NEW_Y + 0.6:                  # still the old lane: keep the shift, search again
                    out, reset = center + np.array([0.0, 0.0, full]), self.n % RESET_EVERY == 0
                else:
                    out, reset = center, False
            if self.n >= SETTLE_N:
                self.state = "IDLE"
            return out, reset
        return center, False
