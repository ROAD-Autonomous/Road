"""R34 privileged bus expert (P0P1 item 3): a GT-driven autopilot for DATA COLLECTION and training labels only.
It reads the GT route polyline, GT actor positions and the GT traffic-light state, so it lives in the harness
(carla_bridge/) and is never imported by road_vision/ (tests/test_r33.py / test_r34.py check the drive path).
- lateral: pure pursuit on the GT lane-centre route from the rear axle (bus wheelbase), lookahead clip(4 + 0.8 v, 6, 18) m
- speed: cruise, capped by route curvature ahead (a_lat 1.2 m/s^2) and by an IDM gap to the nearest GT actor in the
  bus's path (vehicles |d| < 2 m, walkers |d| < 3 m of the route, 0-60 m ahead); red light the bus is at -> stop
- stops: carla_run's StopManager on the GT stop s caps the accel afterwards (docking)
- noise (Roach / CILRS style, DAgger-like recovery data): TriangularNoise adds triangular steering episodes to the
  EXECUTED command; the label is always the clean expert command, so the data holds off-centre states + the
  correction. Spec 'triangular:steer=0.3,p=0.1[,dur=1.0]' = peak |noise| up to 0.3 (CARLA normalised steer), an
  episode starts with probability p per second, lasts dur s (rise then fall). Values are starting values."""
import math
import numpy as np

A_LAT, V_CRUISE = 1.2, 8.0
LEAD_LOOK, VEH_HALF, PED_HALF = 60.0, 2.0, 3.0
IDM_T, IDM_S0, IDM_A, IDM_B = 1.5, 4.0, 1.0, 2.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def pure_pursuit(route, x, y, yaw_deg, v, wheelbase, hint=0, d_off=0.0):
    """(x, y) = rear axle; d_off: R36 recovery hold, pursue the line d_off m LEFT of the lane centre (default 0).
    -> (steer rad LEFT +, route s of the rear axle, d LEFT +, hint)."""
    s, d, hint = route.project(x, y, hint)
    look = float(np.clip(4.0 + 0.8 * v, 6.0, 18.0))
    tx, ty, _ = route.pose(s + look, d_off) if d_off else route.pose(s + look)
    c, sn = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    fwd = (tx - x) * c + (ty - y) * sn
    left = -(-(tx - x) * sn + (ty - y) * c)            # CARLA y is right: left = -(lateral right)
    alpha = math.atan2(left, max(fwd, 0.1))
    return math.atan(2.0 * wheelbase * math.sin(alpha) / math.hypot(fwd, left)), s, d, hint


def curve_speed(route, s, v_cruise=V_CRUISE, look=30.0, a_lat=A_LAT):
    """Speed cap from the sharpest route curvature in the next `look` m (yaw change over 5 m windows)."""
    ss = np.arange(s, s + look, 2.5)
    yaws = np.radians([route.pose(q)[2] for q in ss])
    if len(yaws) < 3:
        return v_cruise
    k = np.abs(np.array([wrap(b - a) for a, b in zip(yaws[:-2], yaws[2:])])) / 5.0
    km = float(k.max()) if len(k) else 0.0
    return v_cruise if km < 1e-4 else min(v_cruise, math.sqrt(a_lat / km))


def idm(v, v0, gap=None, v_lead=0.0):
    a = IDM_A * (1.0 - (v / max(v0, 0.1)) ** 4)
    if gap is not None:
        s_star = IDM_S0 + v * IDM_T + v * (v - v_lead) / (2.0 * math.sqrt(IDM_A * IDM_B))
        a -= IDM_A * (s_star / max(gap, 0.1)) ** 2
    return float(np.clip(a, -4.0, 1.5))


def gt_lead(route, s_front, actors, hint=0):
    """actors: [(x, y, speed, kind 'vehicle'/'walker')] (GT, harness). -> (gap m, lead speed) of the nearest one in the
    bus's path 0-LEAD_LOOK m ahead of the front, or (None, 0)."""
    best = (None, 0.0)
    for x, y, sp, kind in actors:
        s, d, _ = route.project(x, y, hint)
        gap = s - s_front
        if 0.0 < gap < LEAD_LOOK and abs(d) < (VEH_HALF if kind == "vehicle" else PED_HALF):
            if best[0] is None or gap < best[0]:
                best = (gap, sp if kind == "vehicle" else 0.0)
    return best


class Expert:
    def __init__(self, wheelbase, v_cruise=V_CRUISE):
        self.L, self.v0, self.hint = float(wheelbase), float(v_cruise), 0

    def step(self, route, x_rear, y_rear, yaw_deg, v, s_front=None, actors=(), red_light=False, d_off=0.0):
        """-> (steer rad LEFT +, accel m/s^2, info). d_off: R36 recovery hold offset (m LEFT, 0 = lane centre)."""
        steer, s, d, self.hint = pure_pursuit(route, x_rear, y_rear, yaw_deg, v, self.L, self.hint, d_off)
        v_tgt = curve_speed(route, s, self.v0)
        gap, vl = gt_lead(route, s if s_front is None else s_front, actors, self.hint)
        acc = idm(v, v_tgt, gap, vl)
        if red_light:
            acc = min(acc, -2.0 if v > 0.5 else -1.0)
        return steer, acc, dict(xp_s=round(s, 2), xp_d=round(d, 3), xp_vt=round(v_tgt, 2),
                                xp_gap=None if gap is None else round(gap, 1), xp_red=int(bool(red_light)))


def parse_noise(spec):
    """'triangular:steer=0.3,p=0.1[,dur=1.0]' -> dict(kind, steer, p, dur); None / 'none' -> None."""
    if not spec or spec == "none":
        return None
    kind, _, rest = spec.partition(":")
    if kind != "triangular":
        raise ValueError(f"unknown noise kind {kind!r} (triangular)")
    out = dict(kind=kind, steer=0.3, p=0.1, dur=1.0)
    for part in filter(None, rest.split(",")):
        k, v = part.split("=")
        if k not in ("steer", "p", "dur"):
            raise ValueError(f"unknown noise key {k!r}")
        out[k] = float(v)
    if not (0 <= out["steer"] <= 1 and 0 <= out["p"] <= 20 and out["dur"] > 0):
        raise ValueError(f"noise out of range: {out}")
    return out


class TriangularNoise:
    """Steering noise episodes (CARLA normalised steer units) on the executed command only."""

    def __init__(self, cfg, dt, rng):
        self.cfg, self.dt, self.rng = cfg, dt, rng
        self.t, self.amp, self.on = 0.0, 0.0, False
        self.episodes = 0

    def step(self):
        c = self.cfg
        if c is None:
            return 0.0
        if not self.on and self.rng.random() < c["p"] * self.dt:
            self.on, self.t = True, 0.0
            self.amp = float(self.rng.uniform(0.5, 1.0)) * c["steer"] * (1 if self.rng.random() < 0.5 else -1)
            self.episodes += 1
        if not self.on:
            return 0.0
        f = self.t / c["dur"]
        self.t += self.dt
        if f >= 1.0:
            self.on = False
            return 0.0
        return self.amp * (1.0 - abs(2.0 * f - 1.0))


def actor_list(world, ego_id):
    """GT vehicles + walkers other than the ego -> [(x, y, speed, kind)] (harness only)."""
    out, acts = [], world.get_actors()
    for kind in ("vehicle", "walker"):
        for a in acts.filter(kind + ".*"):
            if a.id != ego_id:
                l, v = a.get_location(), a.get_velocity()
                out.append((l.x, l.y, math.hypot(v.x, v.y), kind))
    return out


def red_light(carla, ego):
    try:
        return bool(ego.is_at_traffic_light()) and ego.get_traffic_light_state() == carla.TrafficLightState.Red
    except Exception:
        return False
