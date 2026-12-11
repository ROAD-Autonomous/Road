"""Synthetic world: flat road, kinematic bicycle bus, vehicle actors, pinhole camera renderer with optional realism noise.
Ground truth lives here. Only eval/ may import this module."""
import math
from collections import deque
import numpy as np
import cv2

W, H_IMG = 640, 360
HFOV_DEG = 90.0
F = (W / 2) / math.tan(math.radians(HFOV_DEG / 2))   # 320 px
CX, CY = W / 2, H_IMG / 2
CAM_H = 3.0            # m, camera height (estimate)
WHEELBASE = 6.0        # m, ESTIMATE (city bus approx.)
CAM_FWD = 8.6          # m, rear axle -> front bumper/camera (estimate)
BUS_A_MAX = 5.0        # m/s^2, max service+emergency decel, ESTIMATE (not a measured bus value)
LANE_W = 3.5
EGO_D = -LANE_W / 2
PITCH_AMP = math.radians(0.5)
PITCH_HZ = 0.7


class Road:
    """Centre line (yellow line, d=0) built from (length, curvature) segments."""
    def __init__(self, segments, ds=0.25):
        xs, ys, ps, ss = [0.0], [0.0], [0.0], [0.0]
        nominal = sum(int(length / ds) for length, _ in segments) * ds
        # R4: hidden 160 m straight run-out so the end of the world (grass) never appears within the 150 m render range
        # (it was seen as an in-lane obstacle near end_s: the R3 S1 "phantom lead")
        for length, k in list(segments) + [(160.0, 0.0)]:
            for _ in range(int(length / ds)):
                p = ps[-1]
                xs.append(xs[-1] + ds * math.cos(p + k * ds / 2))
                ys.append(ys[-1] + ds * math.sin(p + k * ds / 2))
                ps.append(p + k * ds)
                ss.append(ss[-1] + ds)
        self.x, self.y, self.psi, self.s = map(np.array, (xs, ys, ps, ss))
        self.ds = ds
        self.length = nominal

    def pose(self, s, d=0.0):
        i = int(np.clip(s / self.ds, 0, len(self.s) - 1))
        p = self.psi[i]
        return self.x[i] - d * math.sin(p), self.y[i] + d * math.cos(p), p

    def project(self, x, y, i_hint=0):
        lo, hi = max(0, i_hint - 200), min(len(self.s), i_hint + 200)
        dx, dy = self.x[lo:hi] - x, self.y[lo:hi] - y
        i = lo + int(np.argmin(dx * dx + dy * dy))
        p = self.psi[i]
        ex, ey = x - self.x[i], y - self.y[i]
        return self.s[i] + ex * math.cos(p) + ey * math.sin(p), -ex * math.sin(p) + ey * math.cos(p), i


class Bus:
    """Kinematic bicycle model, reference = rear axle. Optional 100 ms steering delay."""
    def __init__(self, x, y, psi, v, steer_delay_steps=0):
        self.x, self.y, self.psi, self.v, self.delta = x, y, psi, v, 0.0
        self.buf = deque([0.0] * steer_delay_steps)

    def step(self, steer_cmd, accel_cmd, dt):
        self.buf.append(steer_cmd)
        cmd = self.buf.popleft()
        max_rate = math.radians(30) * dt                     # steering rate limit 30 deg/s
        self.delta += float(np.clip(cmd - self.delta, -max_rate, max_rate))
        self.delta = float(np.clip(self.delta, -math.radians(35), math.radians(35)))
        a = float(np.clip(accel_cmd, -BUS_A_MAX, 1.5))
        self.v = max(0.0, self.v + a * dt)
        self.x += self.v * math.cos(self.psi) * dt
        self.y += self.v * math.sin(self.psi) * dt
        self.psi += self.v * math.tan(self.delta) / WHEELBASE * dt

    def camera(self):
        return (self.x + CAM_FWD * math.cos(self.psi), self.y + CAM_FWD * math.sin(self.psi), self.psi)


class Car:
    """Lead vehicle on the road (s = rear bumper), speed follows phases [(duration, v_target, decel)]."""
    def __init__(self, s, d, v, phases, color=(40, 40, 170), width=1.8, height=1.5, parked=False, lc=None):
        self.s, self.d, self.v, self.phases, self.color = s, d, v, phases, color
        self.L, self.Wd, self.Hh, self.parked = 4.5, width, height, parked
        self.lc = lc                     # R7-3 S9 lane change: (t_start s, d_target m, lateral speed m/s) or None
        self.lc_started = False

    def step(self, t, dt):
        acc_t, vt, dec = 0.0, self.phases[-1][1], self.phases[-1][2]
        for dur, v, de in self.phases:
            if t < acc_t + dur:
                vt, dec = v, de
                break
            acc_t += dur
        a = 1.0 if vt > self.v else -dec
        nv = self.v + a * dt
        self.v = max(0.0, min(nv, vt) if a > 0 else max(nv, vt))
        self.s += self.v * dt
        if self.lc is not None and t >= self.lc[0] and self.d != self.lc[1]:
            self.lc_started = True
            step = self.lc[2] * dt
            self.d = self.lc[1] if abs(self.lc[1] - self.d) <= step else self.d + math.copysign(step, self.lc[1] - self.d)


class Ped:
    """Pedestrian: billboard figure (head, torso, 2 legs) at road coords (s, d). Starts walking (vd m/s, lateral)
    when the bus front is within trigger_m, stops at d_end. Height 1.5-1.9 m."""
    def __init__(self, s, d, rng, vd=1.5, trigger_m=None, d_end=5.0, height=None):
        self.s, self.d, self.vd, self.trigger_m, self.d_end = s, d, vd, trigger_m, d_end
        self.h = height if height is not None else float(rng.uniform(1.5, 1.9))
        pal = [(30, 30, 200), (200, 60, 30), (30, 160, 230), (40, 150, 40), (160, 40, 160), (230, 230, 60)]
        self.shirt = pal[int(rng.integers(len(pal)))]
        self.pants = (35, 30, 30) if rng.random() < 0.5 else (110, 60, 30)
        self.walking, self.walked = False, 0.0

    def step(self, s_front, dt):
        if not self.walking and self.trigger_m is not None and self.s - s_front <= self.trigger_m and self.d < self.d_end:
            self.walking = True
        if self.walking:
            self.d += self.vd * dt
            self.walked += abs(self.vd) * dt
            if self.d >= self.d_end:
                self.walking, self.trigger_m = False, None


class Renderer:
    def __init__(self, road, stop_s=None, seed=0, noise=False, cars=(), peds=(), crosswalk_s=None):
        self.road, self.stop_s, self.noise, self.cars = road, stop_s, noise, list(cars)
        self.peds, self.crosswalk_s = list(peds), crosswalk_s
        rng = self.rng = np.random.default_rng(seed)
        self.pitch = 0.0
        n_dash = int(road.s[-1] / 8) + 2
        ext = np.random.default_rng(seed + 1000)          # R4 run-out items: separate stream keeps R3 noise identical
        n0 = int(road.length / 8) + 2
        self.dash_keep = np.r_[rng.random(n0) > (0.2 if noise else 0.0), ext.random(n_dash - n0) > (0.2 if noise else 0.0)]
        self.dash_worn = np.r_[rng.random(n0) < (0.3 if noise else 0.0), ext.random(n_dash - n0) < (0.3 if noise else 0.0)]
        self.gain0 = rng.uniform(0.65, 1.25) if noise else 1.0
        self.pitch_phase = rng.uniform(0, 2 * math.pi)
        self.shadows, self.stains = [], []
        if noise:
            s = 15.0
            while s < road.length:
                self.shadows.append((s, rng.uniform(1.5, 5.0)))
                s += rng.uniform(20, 45)
            for s in np.arange(10, road.length, 9.0):
                self.stains.append((s + rng.uniform(0, 6), rng.uniform(-6.5, 3), rng.uniform(0.6, 2.0), int(rng.uniform(55, 80))))
            s = road.length + 20.0
            while s < road.s[-1]:
                self.shadows.append((s, ext.uniform(1.5, 5.0)))
                s += ext.uniform(20, 45)
            for s in np.arange(road.length + 10, road.s[-1], 9.0):
                self.stains.append((s + ext.uniform(0, 6), ext.uniform(-6.5, 3), ext.uniform(0.6, 2.0), int(ext.uniform(55, 80))))

    # ---------------- R8-4b: traffic light (new, synthetic) ----------------
    TL_LAMP = {"red": (30, 30, 235), "yellow": (20, 190, 240), "green": (60, 220, 60)}
    TL_OFF = {"red": (25, 25, 60), "yellow": (25, 50, 60), "green": (25, 60, 25)}

    def tl_color(self, t):
        for t_end, col in self.tlight["phases"]:
            if t < t_end:
                return col
        return self.tlight["phases"][-1][1]

    def _draw_tlight(self, img, cam, s_cam, t):
        """White stop line across the ego lane at tlight['s'] and an overhead 3-lamp signal over the ego lane centre
        15 m beyond it (far side of the junction), housing 0.5 m wide x 1.3 m tall at 4.6-5.9 m, lamps 0.35 m."""
        sl = self.tlight["s"]
        self._strip(img, cam, s_cam, sl, sl + 0.5, -3.4, -0.1, (235, 235, 235), 0.25)
        s_sig = sl + self.tlight.get("sig_off", 15.0)
        if s_sig <= s_cam + 1:
            return
        def P(d, z):
            x, y, _ = self.road.pose(s_sig, d)
            return (x, y, z)
        arm = self._proj(cam, [P(-8.3, 5.95), P(EGO_D, 5.95)])
        pole = self._proj(cam, [P(-8.3, 0.0), P(-8.3, 5.95)])
        for seg in (arm, pole):
            if len(seg) == 2:
                cv2.line(img, tuple(map(int, seg[0])), tuple(map(int, seg[1])), (55, 55, 55), 2)
        self._poly(img, cam, [P(EGO_D - 0.25, 4.6), P(EGO_D + 0.25, 4.6), P(EGO_D + 0.25, 5.9), P(EGO_D - 0.25, 5.9)], (28, 28, 28))
        on = self.tl_color(t)
        for k, col in enumerate(("red", "yellow", "green")):
            zc = 5.5 - 0.42 * k
            c = self.TL_LAMP[col] if col == on else self.TL_OFF[col]
            self._poly(img, cam, [P(EGO_D - 0.175, zc - 0.175), P(EGO_D + 0.175, zc - 0.175), P(EGO_D + 0.175, zc + 0.175),
                                  P(EGO_D - 0.175, zc + 0.175)], c)

    def true_horizon(self):
        return CY - F * math.tan(self.pitch)

    def _proj(self, cam, pts):
        cx, cy, cp = cam
        c, s = math.cos(cp), math.sin(cp)
        cpt, spt = math.cos(self.pitch), math.sin(self.pitch)    # pitch > 0 = nose down
        out = []
        for x, y, z in pts:
            X = (x - cx) * c + (y - cy) * s
            Y = -(x - cx) * s + (y - cy) * c
            Zr = z - CAM_H
            Xc, Uc = X * cpt - Zr * spt, X * spt + Zr * cpt
            if Xc < 0.5:
                continue
            out.append((CX - F * Y / Xc, CY - F * Uc / Xc))
        return out

    def _poly(self, img, cam, pts, color):
        p = self._proj(cam, pts)
        if len(p) >= 3:
            cv2.fillPoly(img, [np.round(np.array(p) * 16).astype(np.int32)], color, cv2.LINE_AA, shift=4)

    def _strip(self, img, cam, s_cam, s0, s1, d0, d1, color, step=1.0):
        s0, s1 = max(s0, s_cam + 1.0), min(s1, s_cam + 150.0, self.road.s[-1] - 0.1)
        if s1 <= s0:
            return
        ss = np.append(np.arange(s0, s1, step), s1)
        left = [(*self.road.pose(s, d1)[:2], 0.0) for s in ss]
        right = [(*self.road.pose(s, d0)[:2], 0.0) for s in ss[::-1]]
        self._poly(img, cam, left + right, color)

    def _vplane(self, img, cam, s, d0, d1, z0, z1, color):
        x0, y0, _ = self.road.pose(s, d0)
        x1, y1, _ = self.road.pose(s, d1)
        self._poly(img, cam, [(x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)], color)

    def _lplane(self, img, cam, s0, s1, d, z0, z1, color):
        a, b = self.road.pose(s0, d), self.road.pose(s1, d)
        self._poly(img, cam, [(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)], color)

    def _draw_ped(self, img, cam, p):
        h = p.h
        ph = math.sin(p.walked / 0.7 * math.pi)
        for off in (-0.08 + 0.12 * ph, 0.08 - 0.12 * ph):                                       # legs
            self._vplane(img, cam, p.s, p.d + off - 0.065, p.d + off + 0.065, 0.0, 0.48 * h, p.pants)
        self._vplane(img, cam, p.s, p.d - 0.2, p.d + 0.2, 0.47 * h, 0.83 * h, p.shirt)           # torso
        self._vplane(img, cam, p.s, p.d - 0.09, p.d + 0.09, 0.83 * h, h, (120, 150, 195))         # head

    def render(self, bus, s_cam, t):
        self.pitch = PITCH_AMP * math.sin(2 * math.pi * PITCH_HZ * t + self.pitch_phase) if self.noise else 0.0
        img = np.empty((H_IMG, W, 3), np.uint8)
        yh = int(round(self.true_horizon()))
        img[:yh] = (215, 185, 150)
        img[yh:] = (70, 120, 80)
        cam = bus.camera()
        far = s_cam + 150
        self._strip(img, cam, s_cam, s_cam, far, -7.6, 4.0, (95, 95, 95), 2.0)
        if getattr(self, "sidewalks", True):                                                   # R3 sidewalks (switch for R4 bisection)
            self._strip(img, cam, s_cam, s_cam, far, -10.0, -7.6, (150, 150, 148), 2.0)
            self._strip(img, cam, s_cam, s_cam, far, 4.0, 6.4, (150, 150, 148), 2.0)
        for s, d, sz, g in self.stains:
            if s_cam < s < far:
                self._strip(img, cam, s_cam, s, s + sz, d, d + sz, (g, g, g + 3), 0.5)
        if self.stop_s is not None:
            self._strip(img, cam, s_cam, self.stop_s - 12, self.stop_s, -3.2, -0.3, (150, 95, 60), 0.5)
            self._strip(img, cam, s_cam, self.stop_s, self.stop_s + 0.5, -3.4, -0.1, (235, 235, 235), 0.25)
        self._strip(img, cam, s_cam, s_cam, far, -0.075, 0.075, (0, 200, 230), 1.0)
        self._strip(img, cam, s_cam, s_cam, far, -7.15, -7.0, (230, 230, 230), 2.0)
        self._strip(img, cam, s_cam, s_cam, far, 3.5, 3.65, (230, 230, 230), 2.0)
        k0 = int(s_cam // 8.0)
        for k in range(k0, min(int(far // 8.0) + 1, len(self.dash_keep))):
            if self.dash_keep[k]:
                c = 165 if self.dash_worn[k] else 230
                self._strip(img, cam, s_cam, k * 8.0, k * 8.0 + 3.0, -3.575, -3.425, (c, c, c), 0.5)
        if self.crosswalk_s is not None:                                                     # zebra 0.5 m / 0.5 m, 4 m deep
            for d in np.arange(-7.0, 3.5, 1.0):
                self._strip(img, cam, s_cam, self.crosswalk_s, self.crosswalk_s + 4.0, d, d + 0.5, (230, 230, 230), 1.0)
        if self.shadows:
            m = np.zeros((H_IMG, W), np.uint8)
            for s, depth in self.shadows:
                if s + depth > s_cam and s < far:
                    self._strip(m, cam, s_cam, s, s + depth, -7.6, 4.0, 255, 0.5)
            img = (img * (1.0 - 0.45 * (m[..., None] / 255.0))).astype(np.uint8)
        actors = sorted(self.cars + self.peds, key=lambda a: -a.s)                     # far to near (painter)
        for car in actors:
            if not (s_cam + 1.0 < car.s < far):
                continue
            if isinstance(car, Ped):
                self._draw_ped(img, cam, car)
                continue
            hw = car.Wd / 2
            self._strip(img, cam, s_cam, car.s - 0.3, car.s + car.L, car.d - hw - 0.1, car.d + hw + 0.1, (25, 25, 25), 0.5)  # underbody shadow
            self._vplane(img, cam, car.s, car.d - hw, car.d + hw, 0.35, car.Hh, car.color)                                       # rear body
            self._vplane(img, cam, car.s, car.d - hw + 0.15, car.d + hw - 0.15, 0.95, car.Hh - 0.1, (45, 40, 40))             # rear window
            for a, b in ((car.d - hw, car.d - hw + 0.35), (car.d + hw - 0.35, car.d + hw)):
                self._vplane(img, cam, car.s, a, b, 0.0, 0.6, (18, 18, 18))                                                      # wheels
            if abs(car.d - EGO_D) > 0.5:                                                                                       # side face toward the bus
                sd = car.d + hw if car.d < EGO_D else car.d - hw
                side = tuple(int(c * 0.7) for c in car.color)
                self._lplane(img, cam, car.s, car.s + car.L, sd, 0.35, car.Hh, side)
                self._lplane(img, cam, car.s, car.s + car.L, sd, 0.0, 0.35, (25, 25, 25))
        if self.stop_s is not None and self.stop_s > s_cam + 1:
            x0, y0, _ = self.road.pose(self.stop_s, -8.3)
            x1, y1, _ = self.road.pose(self.stop_s, -9.3)
            sign = self._proj(cam, [(x0, y0, 3.0), (x1, y1, 3.0), (x1, y1, 4.0), (x0, y0, 4.0)])
            pole = self._proj(cam, [(x0, y0, 0.0), (x0, y0, 3.0)])
            if len(pole) == 2:
                cv2.line(img, tuple(map(int, pole[0])), tuple(map(int, pole[1])), (60, 60, 60), 2)
            if len(sign) == 4:
                cv2.fillPoly(img, [np.round(np.array(sign) * 16).astype(np.int32)], (200, 80, 20), cv2.LINE_AA, shift=4)
        if getattr(self, "tlight", None) is not None:
            self._draw_tlight(img, cam, s_cam, t)
        if not self.noise:
            return np.clip(img + self.rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        gain = self.gain0 * (1 + 0.1 * math.sin(0.3 * t))
        k = 1 + int(bus.v / 3)
        f = img.astype(np.float32) * gain
        if k >= 2:
            f = cv2.blur(f, (1, min(k, 5)))                                    # motion blur (vertical approx.)
        return np.clip(f + self.rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)


# ---------------- S5 (R6): boarding passengers + right mirror camera ----------------
MIRROR_YAW = -3 * math.pi / 4     # right-rear facing camera on the front-right corner of the bus (same intrinsics)
MIRROR_RIGHT = 1.3                # m, camera lateral offset to the right of the bus axis


class Rider(Ped):
    """S5 waiting passenger on the stop sidewalk. After the bus has stood still for t_start s it walks to the door
    (d_door) at 1.2 m/s and disappears (boarded)."""
    def __init__(self, s, d, rng, t_start, d_door=-3.3):
        super().__init__(s, d, rng, vd=1.2, trigger_m=None, d_end=d_door)
        self.t_start, self.boarded, self.t_board = t_start, False, None

    def step_board(self, t_still, t, dt):
        if self.boarded or t_still < self.t_start:
            return
        self.walking = True
        self.d += self.vd * dt
        self.walked += self.vd * dt
        if self.d >= self.d_end:
            self.boarded, self.walking, self.t_board = True, False, t


def mirror_pose(bus):
    cx, cy, psi = bus.camera()
    return (cx + MIRROR_RIGHT * math.sin(psi), cy - MIRROR_RIGHT * math.cos(psi), psi + MIRROR_YAW)


def render_mirror(rend, bus, s_cam, t, riders):
    """Right-rear mirror view. Cheap: road / sidewalk / lane lines / stop box / cars / riders, same noise model."""
    pitch0, rend.pitch = rend.pitch, 0.0
    img = np.empty((H_IMG, W, 3), np.uint8)
    img[:int(CY)] = (215, 185, 150)
    img[int(CY):] = (70, 120, 80)
    cam = mirror_pose(bus)
    s0, s1 = max(s_cam - 70.0, 0.1), min(s_cam + 6.0, rend.road.s[-1] - 0.1)

    def strip(a, b, d0, d1, col, step=1.0):
        a, b = max(a, s0), min(b, s1)
        if b <= a:
            return
        ss = np.append(np.arange(a, b, step), b)
        rend._poly(img, cam, [(*rend.road.pose(s, d1)[:2], 0.0) for s in ss] + [(*rend.road.pose(s, d0)[:2], 0.0) for s in ss[::-1]], col)
    strip(s0, s1, -7.6, 4.0, (95, 95, 95), 2.0)
    strip(s0, s1, -10.0, -7.6, (150, 150, 148), 2.0)
    for s, d, sz, g in rend.stains:
        strip(s, s + sz, d, d + sz, (g, g, g + 3), 0.5)
    if rend.stop_s is not None:
        strip(rend.stop_s - 12, rend.stop_s, -3.2, -0.3, (150, 95, 60), 0.5)
    strip(s0, s1, -0.075, 0.075, (0, 200, 230), 1.0)
    strip(s0, s1, -7.15, -7.0, (230, 230, 230), 2.0)
    for k in range(int(s0 // 8.0), int(s1 // 8.0) + 1):
        strip(k * 8.0, k * 8.0 + 3.0, -3.575, -3.425, (230, 230, 230), 0.5)
    if rend.shadows:
        m = np.zeros((H_IMG, W), np.uint8)
        for s, depth in rend.shadows:
            a, b = max(s, s0), min(s + depth, s1)
            if b > a:
                ss = np.append(np.arange(a, b, 0.5), b)
                p = rend._proj(cam, [(*rend.road.pose(q, 4.0)[:2], 0.0) for q in ss] + [(*rend.road.pose(q, -7.6)[:2], 0.0) for q in ss[::-1]])
                if len(p) >= 3:
                    cv2.fillPoly(m, [np.round(np.array(p) * 16).astype(np.int32)], 255, cv2.LINE_AA, shift=4)
        img = (img * (1.0 - 0.45 * (m[..., None] / 255.0))).astype(np.uint8)
    acts = [c for c in rend.cars if s0 - 5 < c.s < s1] + [r for r in riders if not r.boarded and s0 < r.s < s1]
    acts.sort(key=lambda a: -math.hypot(*(np.array(rend.road.pose(a.s, a.d)[:2]) - np.array(cam[:2]))))   # far to near
    for a in acts:
        if isinstance(a, Ped):
            rend._draw_ped(img, cam, a)
            continue
        hw, fs = a.Wd / 2, a.s + a.L
        rend._vplane(img, cam, fs, a.d - hw, a.d + hw, 0.35, a.Hh, a.color)                       # front face (toward the camera)
        rend._vplane(img, cam, fs, a.d - hw + 0.15, a.d + hw - 0.15, 0.8, a.Hh - 0.1, (45, 40, 40))
        rend._lplane(img, cam, a.s, fs, a.d + hw, 0.35, a.Hh, tuple(int(c * 0.7) for c in a.color))  # left side (bus side)
        for q in (a.s + 0.8, fs - 0.8):
            rend._vplane(img, cam, q, a.d + hw - 0.01, a.d + hw, 0.0, 0.6, (18, 18, 18))
    rend.pitch = pitch0
    if not rend.noise:
        return np.clip(img + rend.rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return np.clip(img.astype(np.float32) * rend.gain0 + rend.rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
