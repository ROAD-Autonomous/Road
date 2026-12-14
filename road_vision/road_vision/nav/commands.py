"""R33 command queue (nav_hints=False): road_vision/nav/route_label.py label -> controller hints.
CommandQueue turns the label into the hints the controllers already take (junction.py: dict(kind, d_m); lane_change.py:
dict(kind, d_m)) WITHOUT route geometry:
- an intersection is detected from the camera (perception/junction_detect.py); a detection consumes a command only when
  the odometry route distance is inside its window [s_in - WIN_PRE, s_out + WIN_POST]; when windows overlap (route9
  L 215-250 then R 255-280) the open command with the nearest s_in wins and the earlier open ones count as missed;
- a detection outside the window (false positive) is ignored; a command whose window has passed without a detection is
  dropped (missed); every stop re-anchors the odometry at the stop's label distance and drops the earlier legs. So a
  missed or false intersection cannot shift later commands: the queue never desyncs by more than one window.
- the turn starts D_TURN m (odometry) after the detection; angle / radius are the junction controller's defaults."""
import math
from .route_label import KIND

WIN_PRE, WIN_POST = 25.0, 10.0   # m: consume window around a labelled intersection (detection lead p10 -9 m, odometry
                                 #   drift and the 5 m rounding of the label)
D_TURN = 18.0                    # m from the detection to the turn start (junction hint d_m): eval/nav_r33_eval.py on
                                 #   R27-R31 frames, turn start - detection median +18.1 m (p10 -1.8, p90 +20.3, n 36)
END_M = 50.0                     # m after the turn start that a consumed command stays a hint
LC_LOOK, LC_END = 60.0, 5.0      # m: lane-change hint shown from 60 m before its start until 5 m past its end
# R35 label floor (CARLA_OPTS nh_label_floor, A/B, default off). CARLA R32 turn1_L NH (route_ppt S 55-100 then L 115-165,
# 15 m apart): the L was taken on a rise at label s 96.6-99.6 in 9/10 reps, ~10 m before the D_TURN calibration expects
# (turn start 126 - 18 = 108), so the turn began ~10 m early (3 reps hit the inner corner at full s 177.7, 3 more ended
# 5.8-7.7 m off); in rep 2 the detector stayed on across the 15 m gap (no 2 s quiet), so no rise came until label 148.1
# (50 m late). With the floor: turn start = max(rise + D_TURN, s_in + S_IN_OFF), and a detector that is still ON since
# the previous take takes the next command when the odometry reaches its s_in (level take, turn at s_in + S_IN_OFF).
S_IN_OFF = 8.0                   # m: median (route turn start - label s_in), route_ppt + route9, 15 turns (3..17 m)
# R36 nh_lc_comp (A/B, default off; perception/junction_detect.LcComp): with the lane-frame cue the detector no longer
# rises on the bus's own lane-change yaw, and D_TURN 18 no longer fits: it was calibrated on rises that were partly made
# by the lane change (R33 detection - entry p10 -9.1 m). eval/nav_r33_eval.py on the same R27-R31 frames with the comp
# detector: turn start - detection median +7.8 m (p10 -2.0, p90 +14.3, n 35); detection - entry median +3.8 m (p10 -2.5).
D_TURN_COMP = 8.0


class CommandQueue:
    """Odometry route distance s = anchor s + (odo - anchor odo); anchors: the handover and every completed stop."""

    def __init__(self, label):
        self.cmds, self.lcs = [], []
        for k, g in enumerate(label["legs"]):
            for i, j in enumerate(g["junctions"]):
                self.cmds.append(dict(leg=k, i=i, cmd=j["cmd"], s_in=float(j["s_in_m"]), s_out=float(j["s_out_m"])))
            for c in g["lane_changes"]:
                self.lcs.append(dict(leg=k, side=c["side"], s=float(c["s_m"]), len=float(c.get("len_m") or 10.0)))
        self.ptr = self.lc_k = 0
        self.s0, self.odo0, self.leg = 0.0, 0.0, 0
        self.active, self.taken, self.missed, self.ignored = None, [], [], 0
        self.label_floor, self.on_since_take = False, False
        self.d_turn = D_TURN                             # R36: D_TURN_COMP with nh_lc_comp

    def anchor(self, s_label, odo, leg=None):
        self.s0, self.odo0 = float(s_label), float(odo)
        if leg is not None:
            self.leg = leg
            while self.ptr < len(self.cmds) and self.cmds[self.ptr]["leg"] < leg:
                self.missed.append(self.ptr); self.ptr += 1
            while self.lc_k < len(self.lcs) and self.lcs[self.lc_k]["leg"] < leg:
                self.lc_k += 1

    def s(self, odo):
        return self.s0 + (odo - self.odo0)

    def _take(self, i, odo, s, d_turn):
        d0 = d_turn
        if self.label_floor:                             # R35: never start the turn before s_in + S_IN_OFF
            d0 = max(d_turn, self.cmds[i]["s_in"] + S_IN_OFF - s)
        self.active = dict(kind=KIND[self.cmds[i]["cmd"]], odo0=odo, i=i, d0=d0)
        self.taken.append((i, round(s, 1))); self.ptr = i + 1
        self.on_since_take = True

    def step(self, odo, rise, on=None):
        """-> (turn hint | None, lane-change hint | None, dbg dict). on: detector level (R35 label floor only)."""
        s = self.s(odo)
        if on is not None and not on:
            self.on_since_take = False
        while self.ptr < len(self.cmds) and s > self.cmds[self.ptr]["s_out"] + WIN_POST:
            self.missed.append(self.ptr); self.ptr += 1
        ev = ""
        if rise:                                         # open windows (pointer onward); the one whose s_in is nearest
            open_ = []                                   #   wins, the earlier open ones count as missed
            k = self.ptr
            while k < len(self.cmds) and s >= self.cmds[k]["s_in"] - WIN_PRE:
                open_.append(k); k += 1
            if open_:
                best = min(open_, key=lambda i: abs(s - self.cmds[i]["s_in"]))
                self.missed += list(range(self.ptr, best))
                self._take(best, odo, s, self.d_turn)
                ev = "take"
            else:
                self.ignored += 1; ev = "ignore"
        elif (self.label_floor and on and self.on_since_take and self.ptr < len(self.cmds)
              and s >= self.cmds[self.ptr]["s_in"]):         # R35 level take: still ON since the previous take
            self._take(self.ptr, odo, s, 0.0)
            ev = "take_lvl"
        turn = None
        if self.active is not None:
            d = self.active["d0"] - (odo - self.active["odo0"])
            if d < -END_M:
                self.active = None
            else:
                turn = dict(kind=self.active["kind"], d_m=d)
        while self.lc_k < len(self.lcs) and s > self.lcs[self.lc_k]["s"] + self.lcs[self.lc_k]["len"] + LC_END:
            self.lc_k += 1
        lc = None
        if self.lc_k < len(self.lcs) and self.lcs[self.lc_k]["s"] - s <= LC_LOOK:
            lc = dict(kind=self.lcs[self.lc_k]["side"], d_m=self.lcs[self.lc_k]["s"] - s)
        nxt = self.cmds[self.ptr] if self.ptr < len(self.cmds) else None
        dbg = dict(nh_s=round(s, 1), nh_ev=ev, nh_i=self.ptr, nh_kind=None if turn is None else turn["kind"][0].upper(),
                   nh_d=None if turn is None else round(turn["d_m"], 1), nh_next=None if nxt is None else nxt["cmd"],
                   nh_miss=len(self.missed), nh_ign=self.ignored)
        return turn, lc, dbg


class WPCommandQueue:
    """R4-compliant command queue for the WP head: uses ONLY stop order and per-leg L/S/R turn order.
    Never reads s_in_m, s_out_m, or lane_changes. Advances to the next junction command when the camera
    junction detector leaves a junction (on: True -> False); anchor_leg(leg) resynchronises at each bus stop."""

    def __init__(self, label, off_hold_s=0.6):
        # R4-compliant deduplication: consecutive straight-through sub-junctions ('S', 'S') produce a single
        # continuous camera nh_on pulse with no quiet gap between them (e.g. route9 stop9->stop1 ['S','S','R','S']),
        # so collapse adjacent duplicate 'S' entries while keeping every L/R turn intact.
        self.leg_cmds = []
        for g in label.get("legs", []):
            dedup = []
            for j in g.get("junctions", []):
                c = j["cmd"]
                if c == "S" and dedup and dedup[-1] == "S":
                    continue
                dedup.append(c)
            self.leg_cmds.append(dedup)
        self.off_hold_s = float(off_hold_s)
        self.leg = 0
        self.j_idx = 0
        self._in_jx = False
        self._off_s = 0.0
        self._anchor_odo = 0.0
        self._turn_deg = 0.0
        self.transitions = 0

    def anchor_leg(self, leg, odo=0.0):
        n_legs = len(self.leg_cmds)
        self.leg = (int(leg) % n_legs) if n_legs > 0 else 0
        self.j_idx = 0
        self._in_jx = False
        self._off_s = 0.0
        self._anchor_odo = float(odo)
        self._turn_deg = 0.0

    def current_cmd(self):
        if 0 <= self.leg < len(self.leg_cmds):
            cmds = self.leg_cmds[self.leg]
            if 0 <= self.j_idx < len(cmds):
                return cmds[self.j_idx]
        return "S"

    def step(self, on, dt=0.05, turning=False, v=5.0, odo=None, steer=None, wheelbase=6.0):
        """Update with camera junction detector state (bool) -> current cmd ('L'|'S'|'R')."""
        if float(v) < 0.3 or (odo is not None and float(odo) - self._anchor_odo < 12.0):
            self._off_s = 0.0
            return self.current_cmd()
        on_b = bool(on)
        cmd = self.current_cmd()
        same_dir_turn = (steer is not None) and (
            (cmd == "L" and float(steer) > 0.04) or (cmd == "R" and float(steer) < -0.04)
        )
        still_turning = bool(turning) or same_dir_turn
        if steer is not None and (on_b or self._in_jx or turning):
            d_deg = math.degrees(float(v) * math.tan(float(steer)) / max(float(wheelbase), 1.0) * float(dt))
            if cmd == "L":
                self._turn_deg = max(0.0, self._turn_deg + d_deg)
            elif cmd == "R":
                self._turn_deg = min(0.0, self._turn_deg + d_deg)
            else:
                self._turn_deg += d_deg
            if (cmd == "L" and self._turn_deg >= 35.0) or (cmd == "R" and self._turn_deg <= -35.0):
                self._in_jx = True
        turn_done = (steer is not None) and (
            (cmd == "L" and self._turn_deg >= 70.0) or (cmd == "R" and self._turn_deg <= -70.0)
        )
        turn_over = (steer is not None) and (not on_b) and (
            (cmd == "L" and self._turn_deg >= 82.0) or (cmd == "R" and self._turn_deg <= -82.0)
        )
        if (turn_done and not still_turning) or turn_over:
            self._off_s += float(dt)
            if self._off_s >= min(self.off_hold_s, 0.15):
                if 0 <= self.leg < len(self.leg_cmds) and self.j_idx < len(self.leg_cmds[self.leg]):
                    self.j_idx += 1
                    self.transitions += 1
                self._in_jx = False
                self._off_s = 0.0
                self._turn_deg = 0.0
            return self.current_cmd()
        if float(v) < 1.5:
            self._off_s = 0.0
            return self.current_cmd()
        if on_b:
            self._in_jx = True
            self._off_s = 0.0
        elif self._in_jx:
            if still_turning:
                self._off_s = 0.0
            else:
                self._off_s += float(dt)
                if self._off_s >= self.off_hold_s:
                    turned_ok = True
                    if steer is not None and cmd == "L":
                        turned_ok = (self._turn_deg >= 25.0)
                    elif steer is not None and cmd == "R":
                        turned_ok = (self._turn_deg <= -25.0)
                    if turned_ok and 0 <= self.leg < len(self.leg_cmds) and self.j_idx < len(self.leg_cmds[self.leg]):
                        self.j_idx += 1
                        self.transitions += 1
                    self._in_jx = False
                    self._off_s = 0.0
                    self._turn_deg = 0.0
        return self.current_cmd()
