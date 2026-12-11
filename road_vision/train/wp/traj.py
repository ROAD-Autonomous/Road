"""M0 (NEXT_ARCH 5.4) trajectory reconstruction for the command-conditioned waypoint head. Offline, training/eval only;
road_vision/ never imports this. CARLA 미검증.

Recorder frames (carla_bridge/recorder.py, rec_r34): camera-point pose = route lane centre at the label route_s, shifted
e_cam_m to the LEFT; heading = route yaw - psi_rad (psi = route yaw - bus yaw, LEFT +, CARLA yaw clockwise). route_s is
the full-lap s of eval.carla_segment (loop rotated to begin LEAD_FULL m before route point 0), for full laps and segments.
Future camera points t+0.5 ... t+4.0 s go into the bus frame at t: x forward, y LEFT, metres.

Command (input of the head) = the next junction action in the route label's turn order (L / S / R), held until the bus
leaves that junction. M1: the command labels come from train/wp/cmd_labels.py (stop order, stop positions, turn order and
the camera junction detector only). This module never reads the label's intersection distances; the GT reference used
only to SCORE the labels is train/wp/label_score.py."""
import csv, json, math, os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DT_WP, K = 0.5, 8                       # waypoints every 0.5 s, t+0.5 ... t+4.0 s
CMDS = ("L", "S", "R")
L_CAM = 7.755                           # m, rear axle -> camera point (research/lathead/build_index.py)
Y_SIGN = 1                              # route9 / route_ppt: "y sign +1" in every CARLA log
E_MAX, PSI_MAX = 5.0, 0.8               # same limits as train/lathead/dataset.clean (bus not on the labelled lane)
T_TOL = 0.06                            # s, future frame time tolerance
ROUTES = {"route9": ("carla_bridge/route9.json", "routes/route9.yaml"),
          "route_ppt": ("carla_bridge/route_ppt.json", "routes/route_ppt.yaml")}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def route_frame(row, repo=REPO):
    """-> (RouteFrame of the full-lap s frame, s_pt0 = full-lap s of route point 0 = label s 0)."""
    from carla_bridge import adapter as A
    from eval import carla_route as CR, carla_segment as CS
    pts_xy = CR.load_ppt(os.path.join(repo, ROUTES[row][0]))[0]
    pts, n = CR.loop_points(pts_xy, Y_SIGN, CS.LEAD_FULL)
    rf = A.RouteFrame(pts)
    return rf, float(rf.s[n])


def route_legs(row, repo=REPO):
    """Legs in driving order from the route label: [dict(to=stop id, stop_s=full-lap s of that stop, cmds=[L/S/R ...])].
    Uses only the stop order, the stop positions and the turn order."""
    from road_vision.nav import route_label as RL
    lab = RL.load(os.path.join(repo, ROUTES[row][1]))
    s_pt0 = route_frame(row, repo)[1]
    stop_s = {st["id"]: float(st["s_m"]) + s_pt0 for st in lab["stops"]}
    return [dict(to=g["to"], stop_s=stop_s[g["to"]], cmds=[j["cmd"] for j in g["junctions"]]) for g in lab["legs"]]


def cam_pose(rf, s, e, psi):
    """CARLA world (x, y, heading rad) of the camera point."""
    x, y, yaw = rf.pose(s, e)
    return x, y, math.radians(yaw) - psi


def to_bus(x0, y0, h0, x, y):
    """World points -> bus frame at (x0, y0, h0): (forward, LEFT). CARLA left-handed: right vector (-sin h, cos h)."""
    dx, dy = np.asarray(x) - x0, np.asarray(y) - y0
    c, s = math.cos(h0), math.sin(h0)
    return dx * c + dy * s, dx * s - dy * c


def ok_label(L):
    e, p, s = L.get("e_cam_m"), L.get("psi_rad"), L.get("route_s")
    return e is not None and p is not None and s is not None and abs(e) <= E_MAX and abs(p) <= PSI_MAX


def future_wps(t, x, y, h, valid, k=K, dt=DT_WP, tol=T_TOL):
    """Per frame i: (k, 2) bus-frame future points at t_i + dt*(1..k); NaN where the frame is missing / invalid."""
    t = np.asarray(t, float); n = len(t)
    out = np.full((n, k, 2), np.nan, np.float32)
    for i in range(n):
        if not valid[i]:
            continue
        tg = t[i] + dt * np.arange(1, k + 1)
        j = np.clip(np.searchsorted(t, tg), 0, n - 1)
        jm = np.clip(j - 1, 0, n - 1)
        j = np.where(np.abs(t[jm] - tg) < np.abs(t[j] - tg), jm, j)
        good = (np.abs(t[j] - tg) <= tol) & np.asarray(valid)[j]
        f, l = to_bus(x[i], y[i], h[i], np.asarray(x)[j], np.asarray(y)[j])
        out[i, good, 0], out[i, good, 1] = f[good], l[good]
    return out


def load_labels(d):
    return [json.loads(l) for l in open(os.path.join(d, "labels.jsonl"), encoding="utf-8") if l.strip()]


def run_row(d):
    try:
        return json.load(open(os.path.join(d, "meta.json")))["row"]
    except Exception:
        return os.path.basename(os.path.normpath(d)).split("_2")[0]


STOP_V = 0.3                            # m/s: "stopped" for the stop-state input


def stop_time(t, v, v_stop=STOP_V, t_max=30.0):
    """Seconds since the speed fell below v_stop (0 while moving), clipped to t_max: odometry only (runtime-known)."""
    out, t0 = np.zeros(len(t)), None
    for i in range(len(t)):
        if v[i] < v_stop:
            t0 = t[i] if t0 is None else t0
            out[i] = min(t[i] - t0, t_max)
        else:
            t0 = None
    return out


def reconstruct_run(d, rf, cmd_of):
    """-> list of frame dicts (path, run, row, t, v, t_stop, e, psi, s, in_junction, ctl, cmd, wp (K, 2) list) for frames
    with a valid pose and a command label (cmd_of: frame n -> command index or None = no label). wp entries are NaN when
    the future frame is missing or off the labelled lane."""
    labs = load_labels(d); name = os.path.basename(os.path.normpath(d))
    labs.sort(key=lambda L: L["t"])
    val = [ok_label(L) for L in labs]
    P = [cam_pose(rf, L["route_s"], L["e_cam_m"], L["psi_rad"]) if v else (np.nan, np.nan, np.nan) for L, v in zip(labs, val)]
    x, y, h = (np.array([p[i] for p in P]) for i in range(3))
    tt = [L["t"] for L in labs]
    wp = future_wps(tt, x, y, h, val)
    ts = stop_time(np.array(tt, float), np.array([float(L["v"]) for L in labs]))
    out = []
    for i, L in enumerate(labs):
        c = cmd_of.get(int(L["n"]))
        if not val[i] or c is None:
            continue
        out.append(dict(path=os.path.join(d, "rgb", f"{int(L['n']):06d}.jpg"), run=name, row=run_row(d), t=L["t"],
                        v=float(L["v"]), t_stop=round(float(ts[i]), 2), e=L["e_cam_m"], psi=L["psi_rad"], s=L["route_s"],
                        in_junction=bool(L.get("in_junction")), ctl=L.get("ctl_junction") or "", cmd=int(c),
                        wp=wp[i].tolist()))
    return out


# ---- holdout (vision-driver frames.csv, no route_s) -----------------------------------------------------------------
def read_frames_csv(p):
    R = list(csv.DictReader(open(p, encoding="utf-8")))
    f = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else np.nan
    return {k: np.array([f(r, k) for r in R]) for k in ("t", "v", "gt_lat_m", "gt_lat_cam_m", "gt_yaw_deg") if k in R[0]}


def _solve_cam(rf, s_r, d_r, d_c, L=L_CAM):
    """s of the camera point (lateral d_c) at distance L ahead of the rear axle point (s_r, d_r): bisection."""
    xr, yr, _ = rf.pose(s_r, d_r)
    g = lambda s: math.hypot(rf.pose(s, d_c)[0] - xr, rf.pose(s, d_c)[1] - yr) - L
    lo, hi = s_r, s_r + 2.5 * L
    if g(hi) < 0:
        return hi
    for _ in range(40):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if g(m) < 0 else (lo, m)
    return 0.5 * (lo + hi)


def frenet_track(rf, t, v, d_rear, d_cam, s_cam0, L=L_CAM):
    """GT lateral offsets (rear axle, camera; LEFT +) + speed -> camera points along the route. Rear axle Frenet
    kinematics ds/dt = v cos(psi) / (1 - kappa d) (no slip at the rear axle), heading = rear -> camera chord.
    Returns (s_cam, x_cam, y_cam, heading rad) arrays. s_cam0 = route s of the camera at t[0]."""
    n = len(t)
    lo, hi = s_cam0 - 2.5 * L, s_cam0
    for _ in range(40):                                    # initial rear s: camera solve lands on s_cam0
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if _solve_cam(rf, m, d_rear[0], d_cam[0], L) < s_cam0 else (lo, m)
    s_r = 0.5 * (lo + hi)
    S, X, Y, H = (np.zeros(n) for _ in range(4))
    for i in range(n):
        s_c = _solve_cam(rf, s_r, d_rear[i], d_cam[i], L)
        xr, yr, yaw_r = rf.pose(s_r, d_rear[i]); xc, yc, _ = rf.pose(s_c, d_cam[i])
        h = math.atan2(yc - yr, xc - xr)
        S[i], X[i], Y[i], H[i] = s_c, xc, yc, h
        if i + 1 < n:
            psi = wrap(math.radians(yaw_r) - h)
            dk = (wrap(math.radians(rf.pose(s_r + 1.0)[2]) - math.radians(rf.pose(s_r - 1.0)[2]))) / 2.0
            kl = -dk                                     # LEFT curvature: CARLA yaw decreases in a left turn
            vv = 0.5 * (v[i] + v[i + 1])
            s_r += vv * math.cos(psi) / max(1.0 - kl * d_rear[i], 0.2) * (t[i + 1] - t[i])
    return S, X, Y, H


def dead_reckon(t, v, yaw_deg, L=L_CAM):
    """World yaw (CARLA, deg) + speed -> camera points (rear axle integrated along the heading, no slip)."""
    h = np.radians(np.asarray(yaw_deg, float)); n = len(t)
    xr, yr = np.zeros(n), np.zeros(n)
    for i in range(1, n):
        dt = t[i] - t[i - 1]; vv = 0.5 * (v[i] + v[i - 1])
        hm = h[i - 1] + 0.5 * wrap(h[i] - h[i - 1])
        xr[i] = xr[i - 1] + vv * dt * math.cos(hm); yr[i] = yr[i - 1] + vv * dt * math.sin(hm)
    return xr + L * np.cos(h), yr + L * np.sin(h), h


def wp_at(t_arr, x, y, h, t0, k=K, dt=DT_WP, tol=0.03):
    """Bus-frame future points of the track at t0 (NaN beyond the end)."""
    t_arr = np.asarray(t_arr)
    i = int(np.argmin(np.abs(t_arr - t0)))
    if abs(t_arr[i] - t0) > tol:
        return np.full((k, 2), np.nan)
    out = np.full((k, 2), np.nan)
    for q in range(1, k + 1):
        j = int(np.argmin(np.abs(t_arr - (t0 + dt * q))))
        if abs(t_arr[j] - (t0 + dt * q)) <= tol:
            out[q - 1] = to_bus(x[i], y[i], h[i], x[j], y[j])
    return out


def cv_straight(v, k=K, dt=DT_WP):
    """Constant-velocity straight extrapolation in the bus frame: (v * t, 0)."""
    tt = dt * np.arange(1, k + 1)
    return np.stack([v * tt, np.zeros_like(tt)], -1)
