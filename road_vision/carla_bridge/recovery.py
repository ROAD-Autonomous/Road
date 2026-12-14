"""R36 item 2: recovery-data (DAgger-lite) recorder mode. Harness only (data collection, GT): never imported by road_vision/.

While the GT expert (carla_bridge/expert.py) drives a recorded run, a 'kick' teleports the bus to a lateral offset of
+-lat_lo..lat_hi m from the lane centre (at its current route s) with a yaw offset of +-yaw deg, keeping its speed; the expert
holds that offset line for hold s (pure pursuit on the shifted line: a parallel off-centre bus, the R32 lane-lock state), then
steers back to the centre. The recorder labels (e_cam_m, psi_rad, W_m) are GT geometry, so every frame of the recovery is an
off-centre image with its true offset: the R35 lathead test set was lane-centred (median |e| 0.10 m for predict-0), this adds
the |e| > 1 m states the runtime head must read.

Kick schedule (route s of the bus, full-lap s):
- a kick needs the previous one recovered (|d| < REC_D m and |psi| < REC_PSI deg) or T_MAX s since it;
- the next kick comes gap m after the last one, gap ~ U(gap_lo, gap_hi) divided by the weight w inside the weighted windows
  (default route_ppt bus-stop stretch s 300-430 plus every route turn entry [turn start - 25, turn start + 10]), else 1;
- the target pose must be on a CARLA Driving lane (map.get_waypoint(project_to_road=False)); else |offset| shrinks 1 m at a
  time down to lat_lo, and the kick is skipped when none fits.
- the bus's outer body edge (centre +- HALF_W) must also be on a Driving lane.
Without a hold a kick yields few |e| > 1 m frames: kinematic_yield() (offline) gave a mean of 6.1 frames per kick at 5-7 m/s
because pure pursuit recovers in about 18-20 m; the hold adds hold x rec_hz frames.
Spec 'lat=1:4,yaw=10,gap=30:60,w=3,hold=2:5,win=300:430[,win=...][,turns=1]'. Values are starting values (CARLA 미검증)."""
import math

REC_D, REC_PSI, T_MAX = 0.5, 3.0, 8.0
HALF_W = 1.25                                                   # bus half width (m) for the on-road check
TURN_PRE, TURN_POST = 25.0, 10.0
DEFAULT = "lat=1:4,yaw=10,gap=30:60,w=3,hold=2:5,win=300:430,turns=1"


def parse(spec):
    """-> dict(lat=(lo, hi), yaw, gap=(lo, hi), w, win=[(a, b)], turns bool); None / 'none' -> None; 'default' -> DEFAULT."""
    if not spec or spec == "none":
        return None
    if spec == "default":
        spec = DEFAULT
    out = dict(lat=(1.0, 4.0), yaw=10.0, gap=(30.0, 60.0), w=3.0, hold=(0.0, 0.0), win=[], turns=True, curb=False)
    for part in filter(None, spec.split(",")):
        k, _, v = part.partition("=")
        if k in ("lat", "gap", "win", "hold"):
            lo, hi = (float(x) for x in v.split(":"))
            if hi < lo:
                raise ValueError(f"{k}: hi < lo in {part!r}")
            if k == "win":
                out["win"].append((lo, hi))
            else:
                out[k] = (lo, hi)
        elif k in ("yaw", "w"):
            out[k] = float(v)
        elif k in ("turns", "curb"):
            out[k] = v not in ("0", "false", "False")
        else:
            raise ValueError(f"unknown recovery key {k!r} (lat, yaw, gap, w, hold, win, turns, curb)")
    if not (0 <= out["hold"][0] and out["hold"][1] <= 30 and 0 <= out["lat"][0] and out["lat"][1] <= 6 and 0 <= out["yaw"] <= 30 and out["gap"][0] > 0 and out["w"] >= 1):
        raise ValueError(f"recovery spec out of range: {out}")
    return out


def windows(cfg, turns=(), s0=0.0):
    """Weighted route-s windows (full-lap s). turns: carla_route.route_turns() of the run's route (route s + s0 = full s)."""
    w = list(cfg["win"])
    if cfg["turns"]:
        w += [(a + s0 - TURN_PRE, a + s0 + TURN_POST) for a, *_ in turns]
    return w


class Kicker:
    def __init__(self, cfg, rng, wins=()):
        self.cfg, self.rng, self.wins = cfg, rng, list(wins)
        self.n, self.s_next, self.t_last = 0, None, -1e9
        self.last = None                                        # (d, yaw) of the last kick
        self.skipped = 0
        self.d_off, self.t_rel = 0.0, -1e9                      # hold: expert target offset until t_rel

    def offset(self, t):
        """-> expert target offset now (m LEFT); 0 after the hold."""
        if self.d_off and t >= self.t_rel:
            self.d_off = 0.0
        return self.d_off

    def phase(self, t):
        return "hold" if self.d_off and t < self.t_rel else ("recover" if t - self.t_last < T_MAX and self.n else "none")

    def weight(self, s):
        return self.cfg["w"] if any(a <= s <= b for a, b in self.wins) else 1.0

    def _gap(self, s):
        return float(self.rng.uniform(*self.cfg["gap"])) / self.weight(s)

    def due(self, s, t, d, psi_deg):
        """s full-lap route s, d / psi_deg = GT lateral offset / heading error of the bus (harness). -> bool."""
        if self.s_next is None:
            self.s_next = s + self._gap(s)
        if self.d_off and t < self.t_rel:
            return False
        recovered = abs(d) < REC_D and abs(psi_deg) < REC_PSI
        if not (recovered or t - self.t_rel >= T_MAX):
            return False
        if s >= self.s_next or (self.weight(s) > 1.0 and self.s_next - s > self.cfg["gap"][1] / self.weight(s)):
            return True                                         # (entering a window shortens a long pending gap)
        return False

    def draw(self):
        """-> (d LEFT + m, yaw offset deg LEFT +) of the next kick."""
        lo, hi = self.cfg["lat"]
        d = float(self.rng.uniform(lo, hi)) * (1 if self.rng.random() < 0.5 else -1)
        return d, float(self.rng.uniform(-self.cfg["yaw"], self.cfg["yaw"]))

    def fit(self, d, on_road):
        """Shrink |d| by step (1.0 m default, 0.25 m when curb=True) down to lat_lo until on_road(d) -> d or None."""
        lo = self.cfg["lat"][0]
        step = 0.25 if self.cfg.get("curb") else 1.0
        sg, m = (1 if d >= 0 else -1), abs(d)
        while m >= lo - 1e-9:
            if on_road(sg * m):
                return sg * m
            m -= step
        return None

    def done(self, s, t, d, yaw):
        self.n += 1; self.t_last = t; self.last = (round(d, 3), round(yaw, 2))
        hold = float(self.rng.uniform(*self.cfg["hold"])) if self.cfg["hold"][1] > 0 else 0.0
        self.d_off, self.t_rel = (d if hold > 0 else 0.0), t + hold
        self.s_next = s + self._gap(s)
        return hold

    def skip(self, s):
        self.skipped += 1; self.s_next = s + self._gap(s)


def kick(carla, cmap, ego, route, kicker, s_ctr, s_full, t, hint=0):
    """Teleport the ego (harness, GT): centre at route.pose(s_ctr, d), yaw = route yaw - yaw_left (CARLA yaw: left = lower),
    speed kept along the new heading. -> label dict or None (skipped)."""
    d, yl = kicker.draw()
    tf = ego.get_transform(); vel = ego.get_velocity(); v = math.hypot(vel.x, vel.y)

    curb_mode = bool(kicker.cfg.get("curb"))

    def on_road(dd):
        if curb_mode:
            # Allow right-curb-hugging (-0.45..-1.5m) as long as bus center is on Driving and outer edge stays off sidewalk
            xc, yc, _ = route.pose(s_ctr, dd)
            try:
                wpc = cmap.get_waypoint(carla.Location(x=xc, y=yc, z=tf.location.z), project_to_road=False,
                                        lane_type=carla.LaneType.Driving)
            except TypeError:
                wpc = cmap.get_waypoint(carla.Location(x=xc, y=yc, z=tf.location.z))
            if wpc is None:
                return False
            x, y, _ = route.pose(s_ctr, dd + (0.75 if dd >= 0 else -0.75))
            lt = carla.LaneType.Driving
            for extra_lt in ("Parking", "Shoulder"):
                if hasattr(carla.LaneType, extra_lt):
                    lt = lt | getattr(carla.LaneType, extra_lt)
            try:
                wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=tf.location.z), project_to_road=False, lane_type=lt)
            except TypeError:
                wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=tf.location.z))
            return wp is not None
        x, y, _ = route.pose(s_ctr, dd + (HALF_W if dd >= 0 else -HALF_W))   # outer body edge
        try:
            wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=tf.location.z), project_to_road=False,
                                   lane_type=carla.LaneType.Driving)
        except TypeError:
            wp = cmap.get_waypoint(carla.Location(x=x, y=y, z=tf.location.z))
        return wp is not None

    d = kicker.fit(d, on_road)
    if d is None:
        kicker.skip(s_full)
        return None
    x, y, yaw_r = route.pose(s_ctr, d)
    yaw = yaw_r - yl
    ego.set_transform(carla.Transform(carla.Location(x=x, y=y, z=tf.location.z + 0.05),
                                      carla.Rotation(pitch=tf.rotation.pitch, yaw=yaw, roll=tf.rotation.roll)))
    c, sn = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    ego.set_target_velocity(carla.Vector3D(x=v * c, y=v * sn, z=0.0))
    hold = kicker.done(s_full, t, d, yl)
    return dict(rcv_kick=kicker.n, rcv_d=round(d, 3), rcv_yaw=round(yl, 2), rcv_s=round(s_full, 1), rcv_hold=round(hold, 2))


def kinematic_yield(lat=(1.0, 4.0), yaw=10.0, v=6.0, n=400, seed=0, rec_hz=10.0, cam_fwd=8.6, wheelbase=6.0, e_min=1.0,
                    hold=(0.0, 0.0)):
    """OFFLINE planning estimate (kinematic bicycle + carla_bridge.expert pure pursuit on a straight lane; no CARLA): recorded
    frames per kick with |e_cam| > e_min and the recovery length. -> dict. Not a CARLA measurement."""
    import numpy as np
    from carla_bridge import expert as XP
    from carla_bridge.adapter import RouteFrame
    rng = np.random.default_rng(seed)
    rt = RouteFrame([(float(i), 0.0, 0.0) for i in range(2000)])
    dt, step = 0.05, int(round(1.0 / (rec_hz * 0.05)))
    frames, dist = [], []
    for _ in range(n):
        d = rng.uniform(*lat) * (1 if rng.random() < 0.5 else -1); yl = rng.uniform(-yaw, yaw)
        x, y, h = 50.0, -d, math.radians(-yl)                  # rear axle; CARLA y right, left yaw = lower
        xp = XP.Expert(wheelbase); k, cnt, x0 = 0, 0, x
        th = rng.uniform(*hold) if hold[1] > 0 else 0.0
        for i in range(int((T_MAX * 3 + th) / dt)):
            off = d if i * dt < th else 0.0
            st = xp.step(rt, x, y, math.degrees(h), v, d_off=off)[0]
            xc, yc = x + cam_fwd * math.cos(h), y + cam_fwd * math.sin(h)
            e = -yc
            if i % step == 0 and abs(e) > e_min:
                cnt += 1
            if not off and abs(e) < REC_D and abs(math.degrees(h)) < REC_PSI and i > 0:
                break
            x += v * math.cos(h) * dt; y += v * math.sin(h) * dt
            h -= v / wheelbase * math.tan(st) * dt
        frames.append(cnt); dist.append(x - x0)
    f, L = np.array(frames, float), np.array(dist, float)
    return dict(v=v, kicks=n, frames_gt_e_per_kick=dict(mean=round(float(f.mean()), 1), p10=round(float(np.percentile(f, 10)), 1),
                p90=round(float(np.percentile(f, 90)), 1)), recover_m=dict(mean=round(float(L.mean()), 1),
                p90=round(float(np.percentile(L, 90)), 1)))
