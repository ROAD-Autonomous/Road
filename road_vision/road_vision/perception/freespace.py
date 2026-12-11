"""R25 est-independent road cues (CARLA_OPTS freespace_guard; vision only, no map).
The lane fit can stay steady and wrong (CARLA R24 ppt1 t74-78: est -2..+2.8 at conf 1.0 while the bus crossed the
sidewalk, GT cam -2.7 -> -8.7 m), and every est guard reads est's own statistics. These cues come from the road surface:
- road_mask: asphalt pixels (low saturation, darker than sidewalk paving / kerb; grass is saturated).
- corridor(m, kappa): asphalt fraction of the bus-wide corridor X 5-12 m along the arc of curvature kappa.
- best_arc: the arc with the most asphalt (the drivable direction).
- d_right: lateral distance from the corridor centre at X 8 m to the right road boundary (thin paint gaps bridged).
Offline numbers: reports/R15.md 14."""
import math
import numpy as np
import cv2
from .. import config as C
from . import distance as D

S_MAX, V_MAX = 45, 140           # HSV asphalt (Town10: road V 122-141 S 27-30; sidewalk V 175-215; grass S > 100)
X_NEAR, X_FAR, HALF_W = 5.0, 12.0, 1.2
ARCS = np.linspace(-0.12, 0.12, 25)
GAP_M = 0.35                     # a non-asphalt run up to this wide (lane paint) does not end the road


def road_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] < S_MAX) & (hsv[..., 2] < V_MAX)


def _sample(m, X, Y):
    u, v = D.ground_to_pixel(X, Y)
    u, v = np.round(u).astype(int), np.round(v).astype(int)
    ok = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
    out = np.zeros(X.shape, bool)
    out[ok] = m[v[ok], u[ok]]
    return out, ok


_XG, _OG = np.meshgrid(np.linspace(X_NEAR, X_FAR, 8), np.linspace(-HALF_W, HALF_W, 7))


def corridor(m, kappa):
    a, ok = _sample(m, _XG, kappa * _XG ** 2 / 2 + _OG)
    return float(a[ok].mean()) if ok.any() else 0.0


def best_arc(m, kappa_now=0.0):
    """-> (kappa, asphalt fraction): the most drivable arc; ties go to the arc nearest the current one."""
    sc = np.array([corridor(m, k) for k in ARCS]) - 1e-3 * np.abs(ARCS - kappa_now)
    i = int(np.argmax(sc))
    return float(ARCS[i]), float(sc[i] + 1e-3 * abs(ARCS[i] - kappa_now))


def d_right(m, kappa=0.0, X=8.0, max_m=8.0, step=0.05):
    """Distance (m) to the right from the arc centre at X to where asphalt ends (gaps <= GAP_M bridged); None = no road."""
    y0 = kappa * X * X / 2
    ys = y0 - np.arange(0.0, max_m, step)
    a, ok = _sample(m, np.full(ys.shape, X), ys)
    a &= ok
    if not a[:int(0.5 / step)].any():
        return None
    gap, last = 0, 0.0
    for i, s in enumerate(a):
        if s:
            gap, last = 0, i * step
        else:
            gap += 1
            if gap * step > GAP_M:
                break
    return last


FRAC_MIN = {"color": 0.30, "yolop": 0.80}   # corridor road fraction below this = not road (yolop: non-drivable >= 0.20,
                                            #   research/yolop/YOLOP_EVAL.md)
FRAC_UNC = 0.45                  # R26 color+yolop320: color 0.30-0.45 is uncertain -> YOLOP decides (reports/R15.md 15)
ADJ_M = 3.5                      # R25b: YOLOP d_R(10 m) >= this = the bus is probably left of the rightmost lane (log only)


class Distrust:
    """EMA of 'the corridor along the commanded arc is not road' -> distrust (enter at EMA > ON, leave below OFF)."""
    FRAC, ALPHA, ON, OFF = 0.30, 0.3, 0.6, 0.2

    def __init__(self):
        self.ema, self.on = 0.0, False

    def step(self, frac, frac_min=None):
        fmin = self.FRAC if frac_min is None else frac_min
        self.ema += self.ALPHA * ((1.0 if frac < fmin else 0.0) - self.ema)
        if self.ema > self.ON:
            self.on = True
        elif self.ema < self.OFF:
            self.on = False
        return self.on


class Consec:
    """R27 fs_lane firing: on after N consecutive 'not road' evaluations, off after N consecutive clearly-road ones.
    step(x): x = 0 not road, 0.5 ambiguous, 1 clearly road. Offline replay: reports/R15.md 16 (eval/fs_fire_eval.py)."""

    def __init__(self, n=3):
        self.n, self.lo, self.hi, self.on, self.ema = n, 0, 0, False, 0.0

    def step(self, x, _unused=None):
        self.lo = self.lo + 1 if x < 0.25 else 0
        self.hi = self.hi + 1 if x > 0.75 else 0
        if self.lo >= self.n:
            self.on = True
        elif self.hi >= self.n:
            self.on = False
        return self.on

    def reset(self):
        self.lo = self.hi = 0
        self.on = False


class Anchor:
    """R27 fs_lane: the last good lane estimate as a straight lane-centre line in the odometry frame (camera point pose
    x, y, psi from the planner's slew odometry). est is the camera offset from the lane centre (left +); th the lane
    heading in the camera frame. Vision + odometry only."""

    def __init__(self):
        self.p0, self.h, self.s0, self.kap, self.t0 = None, 0.0, 0.0, 0.0, 0.0

    def set(self, x, y, psi, est, th, s, kap=0.0):
        self.p0 = (x + est * math.sin(psi), y - est * math.cos(psi))   # lane centre point (est left + -> centre to the right)
        self.h, self.s0, self.kap = psi + th, s, (kap if abs(kap) >= 1e-4 else 0.0)

    def offset(self, x, y, psi):
        """-> (e, dpsi): camera point lateral offset from the anchor path (left +), heading relative to the path. The path
        is the lane line at the anchor (straight, or an arc of curvature kap)."""
        if self.kap == 0.0:
            dx, dy = x - self.p0[0], y - self.p0[1]
            return -math.sin(self.h) * dx + math.cos(self.h) * dy, (psi - self.h + math.pi) % (2 * math.pi) - math.pi
        r = 1.0 / self.kap
        ox, oy = self.p0[0] - r * math.sin(self.h), self.p0[1] + r * math.cos(self.h)
        d = math.hypot(x - ox, y - oy)
        tang = math.atan2(y - oy, x - ox) + math.copysign(math.pi / 2, self.kap)
        return math.copysign(abs(r) - d, self.kap), (psi - tang + math.pi) % (2 * math.pi) - math.pi

    def line_y(self, e, dpsi, X):
        """Anchor path Y (left +) at camera-frame distance X ahead (small-angle form for the arc)."""
        return (-e - X * math.sin(dpsi)) / max(math.cos(dpsi), 0.2) + self.kap * X * X / 2

    def pursuit_kappa(self, e, dpsi, L):
        X = L
        Y = self.line_y(e, dpsi, X)
        return 2.0 * Y / (X * X + Y * Y)


_XS = np.linspace(X_NEAR, X_FAR, 8)


def lane_arcs(m, kappa_now, yl=None, anchor_y=None, band=1.5, half_w=HALF_W, min_frac=0.30):
    """R27: best_arc restricted to arcs that keep the bus body right of a seen yellow centre line (yl: dict y8, slope)
    and the arc centre within band of the anchor line (anchor_y: callable X -> Y), with road fraction >= min_frac.
    -> (kappa, frac) or None if none."""
    best = None
    for k in ARCS:
        a = k * _XS ** 2 / 2
        if yl is not None and np.any(a + half_w > yl["y8"] + yl["slope"] * (_XS - 8.0)):
            continue
        if anchor_y is not None and np.any(np.abs(a - np.array([anchor_y(x) for x in _XS])) > band):
            continue
        f = corridor(m, k)
        if f < min_frac:
            continue
        sc = f - 1e-3 * abs(k - kappa_now)
        if best is None or sc > best[1]:
            best = (float(k), sc)
    return None if best is None else (best[0], corridor(m, best[0]))


def curb_arcs(mask_y, m, kappa_now, yl, W, min_frac=0.30):
    """R28 fs_lane + lat_ref=curb: among arcs right of a seen yellow line with road fraction >= min_frac (mask m), the
    arc whose right road boundary at X 10 m (YOLOP mask, measured from the arc point) is closest to W, i.e. the arc that
    keeps the bus on the lane centre W left of the curb along the curve. -> (kappa, frac) or None."""
    best = None
    for k in ARCS:
        a = k * _XS ** 2 / 2
        if yl is not None and np.any(a + HALF_W > yl["y8"] + yl["slope"] * (_XS - 8.0)):
            continue
        f = corridor(m, k)
        if f < min_frac:
            continue
        d = d_right(mask_y, k, X=10.0)
        if d is None:
            continue
        sc = abs(d - W) + 1e-3 * abs(k - kappa_now)
        if best is None or sc < best[1]:
            best = (float(k), sc, f)
    return None if best is None else (best[0], best[2])
