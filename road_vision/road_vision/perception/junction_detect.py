"""R32/R33 vision intersection detector (nav_hints=False; CARLA_OPTS A/B, default nav_hints=True = old route hints).
Cues already computed every frame, no map, no route: the right road edge at X 10 m (YOLOP drivable mask d_R(10), else
the colour road mask d_R(10)) jumps out when a side road opens on the right, and the lane fit is lost on the junction
floor (no markings). An intersection is declared when, over the last N frames (moving), at least FRAC of them show
d_R(10) > DR_OPEN or lane conf < CONF_LO; it ends after N_END quiet frames. Offline / CARLA 미검증 (reports/R15.md 22)."""
import math
from collections import deque

DR_OPEN, CONF_LO = 6.0, 0.5       # m (lane centre ~1.75 + lane 3.5 + margin), lane conf
N, FRAC, N_END = 20, 0.6, 40      # 1 s window at 20 Hz, 60 %, 2 s quiet to end
V_MIN = 1.0                       # m/s: no update while (nearly) stopped


X_D10 = 10.0                      # m: look-ahead of the d_R(10) cue
# R36 lane-frame cue during the bus's own lane change (CARLA_OPTS nh_lc_comp, A/B, default off). R35 g2 turn1_L (route_ppt
# S 55-100, lane change left at label 95-105, L 115-165): all 16 early L takes (label s 97.3-100.3, s_in 115) were rises
# during the bus's own SHIFT: the bus had yawed 10.0-18.9 deg left since the shift start but moved only 0.32-0.63 m, and
# d_R(10) went from 3.9-5.65 m to 7.7-7.95 m; X tan(dpsi) = 1.8-3.4 m. d_R(10) is measured in the bus frame, so the bus's
# own heading and lateral shift move the "right edge" across DR_OPEN. With comp: d_R(10) - X tan(dpsi since the shift
# start, odometry) - lateral shift of the bus's own lane changes since the last turn (commanded), and no conf hits while
# the lane change runs (the lane fit is switched to the new lane by the lane change itself).


class LcComp:
    """Own-manoeuvre terms for the detector (vision / odometry / controller state only, no map, no GT)."""

    def __init__(self):
        self.psi0, self.lat_done, self.last_off, self.prev_lc, self.prev_js = None, 0.0, 0.0, "IDLE", None

    def step(self, lc_state, lc_off, jpsi, js):
        """lc_state IDLE/SHIFT/SETTLE, lc_off = commanded lateral shift of the current lane change (m, left +), jpsi =
        odometry yaw (rad, left +), js = junction controller state. -> dict(dpsi, lat, active)."""
        lc_state = lc_state or "IDLE"
        if self.prev_js == "TURN" and js != "TURN":
            self.lat_done = 0.0                              # a new road after the turn: lane offset unknown -> 0
        self.prev_js = js
        if lc_state != "IDLE" and self.prev_lc == "IDLE":
            self.psi0 = jpsi
        if lc_state == "IDLE" and self.prev_lc != "IDLE":
            self.lat_done += self.last_off; self.psi0 = None
        self.prev_lc = lc_state
        if lc_state != "IDLE":
            self.last_off = float(lc_off or 0.0)
        lat = self.lat_done + (self.last_off if lc_state != "IDLE" else 0.0)
        dpsi = 0.0 if (self.psi0 is None or jpsi is None) else jpsi - self.psi0
        return dict(dpsi=dpsi, lat=lat, active=lc_state != "IDLE")


class JunctionDetector:
    def __init__(self):
        self.win, self.on, self.quiet, self.n = deque(maxlen=N), False, 0, 0
        self.d10c = None                                     # R36: last compensated d_R(10) (dbg)

    def step(self, v, d10, conf, comp=None):
        """-> (in_junction, rising_edge). comp (R36 nh_lc_comp): LcComp.step() dict or None (R33 behaviour)."""
        if v < V_MIN:
            return self.on, False
        conf_hit = conf < CONF_LO
        if comp is not None:
            if d10 is not None:
                d10 = d10 - X_D10 * math.tan(comp["dpsi"]) - comp["lat"]
            if comp["active"]:
                conf_hit = False
        self.d10c = d10
        hit = (d10 is not None and d10 > DR_OPEN) or conf_hit
        self.win.append(hit)
        frac = sum(self.win) / len(self.win)
        rise = False
        if not self.on and len(self.win) == N and frac >= FRAC:
            self.on, rise, self.quiet, self.n = True, True, 0, self.n + 1
        elif self.on:
            self.quiet = 0 if hit else self.quiet + 1
            if self.quiet >= N_END:
                self.on = False
                self.win.clear()
        return self.on, rise
