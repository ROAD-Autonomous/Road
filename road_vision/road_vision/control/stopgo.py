"""M2 stop/go outside the waypoint head (OPTS["stopgo"], default off; offline, CARLA 미검증).
Departure from a bus stop = a rule: the stop-position label (the bus is stopped at a stop of the route's stop order) plus a
dwell timer. Vision is the only veto: the departure waits while the path ahead is not clear (an ego-lane vehicle or a
person in the bus corridor nearer than VETO_Z, or a YOLOP drivable-area row in the corridor that is mostly not drivable).
The waypoint head is not asked to decide stop/go; it is judged on moving frames only.
  sg = StopGo(); state = sg.step(dt, v, at_stop, blocked)        # "DRIVE" | "DWELL" (hold) | "GO"
  blocked, why = path_blocked(vehicles, persons, drivable)       # vision veto"""
import numpy as np
from .. import config as C

DWELL_S = 3.0        # s, minimum dwell at a bus stop (= planner S5 DWELL_MIN_S)
CLEAR_S = 1.0        # s, path seen clear continuously before departing (= planner S5 DEPART_CLEAR_S)
STOP_V = 0.3         # m/s, "stopped" (= train/wp/traj.STOP_V)
VETO_Z = 10.0        # m ahead of the camera checked for a clear path (design value, not tuned on data)
AT_STOP_BEFORE_M, AT_STOP_AFTER_M = 10.0, 3.0   # stop-position label window around a stop's s (design values, not tuned)
ROW_FREE_MIN = 0.5   # a corridor row (one range) with less than this drivable share is an obstacle in the drivable area
_ZS = np.arange(C.BLIND_Z + 0.5, VETO_Z + 1e-6, 0.5)
_YS = np.linspace(-C.BUS_HALF_W, C.BUS_HALF_W, 7)


def at_stop(s, stop_s_list):
    """Stop-position label: route position s (odometry) within [stop - AT_STOP_BEFORE_M, stop + AT_STOP_AFTER_M] of a
    stop of the route's stop order."""
    return s is not None and any(-AT_STOP_BEFORE_M <= s - x <= AT_STOP_AFTER_M for x in stop_s_list)


def drivable_rows(mask, zs=_ZS, ys=_YS):
    """Drivable share of each range row of the straight bus corridor in a bool image mask (True = drivable)."""
    from ..perception.distance import ground_to_pixel
    Z, Y = np.meshgrid(zs, ys, indexing="ij")
    u, v = ground_to_pixel(Z, Y)
    u, v = np.round(u).astype(int), np.round(v).astype(int)
    ok = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    hit = np.zeros(Z.shape, bool); hit[ok] = mask[v[ok], u[ok]]
    n = ok.sum(1)
    return np.where(n > 0, hit.sum(1) / np.maximum(n, 1), 1.0)


def path_blocked(vehicles=(), persons=(), drivable=None, veto_z=VETO_Z):
    """vehicles: ego-lane vehicle detections, dicts with Z_ground (None if bottom-clipped = nearer than the image bottom)
    or Z; persons: dicts with Z, Y (lateral offset to the bus axis / lane centre, m); drivable: YOLOP bool mask or None.
    -> (blocked, reasons list)."""
    why = []
    for d in vehicles:
        z = d.get("Z_ground", d.get("Z"))
        if d.get("clipped") or z is None or z < veto_z:
            why.append(("vehicle", None if z is None else round(float(z), 1)))
    for p in persons:
        if p["Z"] < veto_z and abs(p["Y"]) < C.CORRIDOR_HALF:
            why.append(("person", round(float(p["Z"]), 1)))
    if drivable is not None:
        rows = drivable_rows(drivable)
        bad = np.nonzero(rows < ROW_FREE_MIN)[0]
        if len(bad):
            why.append(("drivable", round(float(_ZS[bad[0]]), 1)))
    return bool(why), why


class StopGo:
    """DRIVE -> DWELL when stopped at a stop position; DWELL -> GO once dwell >= DWELL_S and the path has been clear for
    CLEAR_S (only the vision 'blocked' flag can hold it past the dwell); GO -> DRIVE after leaving the stop position."""

    def __init__(self, dwell_s=DWELL_S, clear_s=CLEAR_S):
        self.dwell_s, self.clear_s = dwell_s, clear_s
        self.state, self.t_dwell, self.t_clear = "DRIVE", 0.0, 0.0

    def step(self, dt, v, at_stop, blocked):
        if self.state == "DRIVE":
            if at_stop and v < STOP_V:
                self.state, self.t_dwell, self.t_clear = "DWELL", 0.0, 0.0
        elif self.state == "DWELL":
            self.t_dwell += dt
            self.t_clear = 0.0 if blocked else self.t_clear + dt
            if self.t_dwell >= self.dwell_s and self.t_clear >= self.clear_s:
                self.state = "GO"
        elif self.state == "GO" and not at_stop:
            self.state = "DRIVE"
        return self.state

    @property
    def hold(self):
        return self.state == "DWELL"
