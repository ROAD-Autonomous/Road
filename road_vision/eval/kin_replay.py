"""R11: kinematic replay of the CARLA lane_only curve exit (no rendering, no CARLA): ideal lane perception (the true
lane-centre line fitted Y = aX^2 + bX + c in the camera frame over X 6-30 m, as LaneDetector reports it), the planner's
steering law, kinematic bicycle (rear axle reference). Path: straight 40 m, arc of radius R turning RIGHT by `turn` deg,
straight 80 m. Returns the rear-axle and camera lateral errors over time. Used to separate controller geometry from
CARLA vehicle dynamics; not a CARLA result."""
import math
import numpy as np
from road_vision import config as C
from road_vision.control import pure_pursuit

def path(R=30.0, turn=90.0, l0=40.0, l1=80.0, ds=0.1):
    pts, x, y, h = [], 0.0, 0.0, 0.0
    for s in np.arange(0, l0, ds):
        pts.append((x, y, h)); x += ds * math.cos(h); y += ds * math.sin(h)
    n = int(math.radians(turn) * R / ds)
    for _ in range(n):                                   # right turn: heading decreases (x fwd, y LEFT, sim convention)
        pts.append((x, y, h)); x += ds * math.cos(h); y += ds * math.sin(h); h -= ds / R
    for s in np.arange(0, l1, ds):
        pts.append((x, y, h)); x += ds * math.cos(h); y += ds * math.sin(h)
    return np.array(pts)

def lateral(P, x, y, i0=0):
    lo, hi = max(0, i0 - 400), min(len(P), i0 + 400)
    d2 = (P[lo:hi, 0] - x) ** 2 + (P[lo:hi, 1] - y) ** 2
    i = lo + int(np.argmin(d2))
    h = P[i, 2]
    return -(x - P[i, 0]) * math.sin(h) + (y - P[i, 1]) * math.cos(h), i     # LEFT +

def camera_fit(P, cx, cy, psi, i):
    sel = P[i: i + 400]
    dx, dy = sel[:, 0] - cx, sel[:, 1] - cy
    X = dx * math.cos(psi) + dy * math.sin(psi); Y = -dx * math.sin(psi) + dy * math.cos(psi)
    m = (X >= 6.0) & (X <= 30.0)
    return np.polyfit(X[m], Y[m], 2) if m.sum() > 10 else None

def path_from_kappa(s, kappa, ds=0.1):
    """Path through (0, 0) heading +x with curvature kappa(s) (left +), sampled every ds."""
    pts, x, y, h = [], 0.0, 0.0, 0.0
    for q in np.arange(0.0, float(s[-1]), ds):
        pts.append((x, y, h)); k = float(np.interp(q, s, kappa))
        x += ds * math.cos(h); y += ds * math.sin(h); h += ds * k
    return np.array(pts)

def simulate(R=30.0, turn=90.0, v=3.0, cam_fwd=7.755, cam_fwd_ctl=None, steer_fn=None, L=None, dt=0.05, tau=0.0,
             P=None, v_fn=None, t_max=400.0):
    """cam_fwd: true rear axle -> camera (CARLA fusorosa 5.14 + 2.615 = 7.755 m). cam_fwd_ctl: what the controller
    assumes (C.CAM_FWD if None). steer_fn(center_fit, v) -> delta (default pure_pursuit.steer). tau: steering lag (s).
    R12: P = explicit path (path_from_kappa), v_fn(s_travelled) = speed profile (default constant v).
    Rows: t, rear lateral error, camera lateral error, steer, speed, distance travelled."""
    P = path(R, turn) if P is None else P
    L = L or C.WHEELBASE
    old = C.CAM_FWD
    C.CAM_FWD = cam_fwd_ctl if cam_fwd_ctl is not None else old
    steer_fn = steer_fn or pure_pursuit.steer
    x, y, psi, i, delta, odo = 0.0, 0.0, 0.0, 0, 0.0, 0.0
    out = []
    try:
        for k in range(int(t_max / dt)):
            vk = v if v_fn is None else float(v_fn(odo))
            e_r, i = lateral(P, x, y, i)
            cx, cy = x + cam_fwd * math.cos(psi), y + cam_fwd * math.sin(psi)
            e_c, ic = lateral(P, cx, cy, i)
            if ic >= len(P) - 350:
                break
            fit = camera_fit(P, cx, cy, psi, ic)
            cmd = steer_fn(fit, vk) if fit is not None else 0.0
            delta = cmd if tau <= 0 else delta + (cmd - delta) * (1 - math.exp(-dt / tau))
            out.append((k * dt, e_r, e_c, delta, vk, odo))
            x += vk * math.cos(psi) * dt; y += vk * math.sin(psi) * dt; psi += vk * math.tan(delta) / L * dt; odo += vk * dt
    finally:
        C.CAM_FWD = old
    return np.array(out)

def carla_segment(frames_csv, cam_fwd, t0=8.0, t1=38.0, lead=20.0, L_sim=None):
    """R12: rebuild the road of a CARLA lane_only dump from its GT. Path curvature per frame is the mean of two estimates:
    geometric  kappa = -2 (e_cam - e_rear - F psi) / F^2   (camera point F ahead of the rear axle on an arc)
    kinematic  kappa = tan(steer) / L_sim - dpsi/dt / v    (planner curvature; the adapter maps it to the CARLA bus)
    with psi = d(e_rear)/dt / v the heading relative to the road. Returns (path, v_fn(s), s_of_t(t), lead, kappa_geo,
    kappa_kin, t) where s is the rear-axle distance along the rebuilt path."""
    import csv
    L_sim = L_sim or C.WHEELBASE
    rows = list(csv.DictReader(open(frames_csv, encoding="utf-8-sig")))
    f = lambda k: np.array([float(r[k]) for r in rows])
    t, er, ec, v, st = f("t"), f("gt_lat_m"), f("gt_lat_cam_m"), f("v"), f("steer_rad")
    sm = lambda x, k=9: np.convolve(x, np.ones(k) / k, "same")
    psi = np.gradient(sm(er), t) / np.maximum(v, 0.5)
    kg = -2 * (ec - er - cam_fwd * psi) / cam_fwd ** 2
    kk = np.tan(st) / L_sim - np.gradient(sm(psi), t) / np.maximum(v, 0.5)
    kap = sm(0.5 * (kg + kk), 5)
    m = (t >= t0) & (t <= t1)
    s = np.concatenate([[0.0], np.cumsum(v[m][:-1] * np.diff(t[m]))])
    S = np.concatenate([[0.0, lead - 0.1], s + lead, [s[-1] + lead + 60]])
    K = np.concatenate([[0, 0], kap[m], [0]])
    vS = np.concatenate([[v[m][0], v[m][0]], v[m], [v[m][-1]]])
    s_of_t = lambda tq: float(np.interp(tq, t[m], s)) + lead
    return path_from_kappa(S, K), (lambda q: float(np.interp(q, S, vS))), s_of_t, lead, kg, kk, t
