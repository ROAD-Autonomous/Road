"""R14: kinematic replay of the whole route9 loop (carla_bridge/route9.json) with the R14 junction state machine and the
route turn-by-turn hints. Not CARLA: kinematic bicycle (C.WHEELBASE), first-order steering lag, lane perception =
the true route centre-line fitted in the camera frame (eval.kin_replay.camera_fit) except inside junction zones
(turn start - 30 m .. turn end + 12 m, by camera position) where it is one of
  ideal  true fit (lane markings through the junction)
  lost   no fit (conf 0)
  curb   true fit shifted CURB_M to the right with conf 1 (the CARLA R13 route_ppt curb lock)
Hints come from eval.carla_route.TurnHints on an odometry with ODO_ERR scale error. Reports per turn: max |lateral
error| of the rear axle inside the zone and in the 30 m after it, and the lap maximum outside the zones.
python -m eval.route9_replay [--out reports/r14/route9_replay]"""
import argparse, json, math, os, sys
import numpy as np
from road_vision import config as C
from road_vision.control import junction as J, pure_pursuit, lane_change as LC
from eval import carla_route as CR, kin_replay as KR
from carla_bridge import adapter as A

CURB_M, ODO_ERR, V_CRUISE, A_MAX, TAU, DT = -4.0, 1.03, 8.0, 1.0, 0.3, 0.05
ZONE_PRE, ZONE_POST = 30.0, 12.0
OFF_M = 3.0                     # m, |rear-axle lateral error| at which the bus has left its lane (run ends)


def sim_path(route, ds=0.1):
    """Route (CARLA frame, left-handed) -> sim right-handed path (x, y, heading) sampled every ds along s."""
    s = np.asarray(route.s, float)
    q = np.arange(0.0, s[-1], ds)
    x = np.interp(q, s, route.x); y = -np.interp(q, s, route.y)
    h = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    k = max(1, int(1.0 / ds))
    h = np.convolve(np.pad(h, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")
    return np.c_[x, y, h], q


def camera_fit(P, cx, cy, psi, i, x_far=30.0, x_near=6.0, shift=None):
    """Lane-centre fit as the camera sees it: the contiguous stretch of road ahead that lies in the field of view
    (X_near <= X <= x_far, |Y| <= X tan(HFOV/2)). eval.kin_replay.camera_fit fits every point with X in 6-30 m,
    which folds back over a 90 deg junction turn. Quadratic over >= 8 m of visible road, else linear, else None."""
    sel = P[i: i + 500]
    dx, dy = sel[:, 0] - cx, sel[:, 1] - cy
    X = dx * math.cos(psi) + dy * math.sin(psi); Y = -dx * math.sin(psi) + dy * math.cos(psi)
    dh = np.abs((sel[:, 2] - psi + math.pi) % (2 * math.pi) - math.pi)
    if shift is not None:                                   # R15: points of the lane the bus is in (route - lane shift)
        sh = shift[i: i + len(sel)]
        X, Y = X + sh * np.sin(sel[:, 2] - psi), Y - sh * np.cos(sel[:, 2] - psi)
    vis = (X >= x_near) & (X <= x_far) & (np.abs(Y) <= X * C.CX / C.F) & (dh <= math.radians(60.0))   # a lane line at
    #                                                     > 60 deg to the bus axis is a crossing road, not this lane
    if not vis.any():
        return None
    a = int(np.argmax(vis)); b = a + (int(np.argmin(vis[a:])) if not vis[a:].all() else len(vis) - a)
    X, Y = X[a:b], Y[a:b]
    if len(X) < 20:
        return None
    span = X.max() - X.min()
    if span < 2.0:
        return None
    return np.polyfit(X, Y, 2) if span > 8.0 else np.r_[0.0, np.polyfit(X, Y, 1)]


def lane_shift(lcs, q, turns=()):
    """R15: lanes parallel to the route; without this the replay's 'perception' would follow the route's lane changes
    by itself. R16: returns n(s), the route's lane index (left +1 per change, linear over the change), and w(s), the lane
    width of the road at s (a road runs from one turn start to the next; its width is the offset of its lane change,
    LANE_W if it has none). Lane j lies at route + (j - n) w. R15 summed metres of shift over the lap with the last
    change's width: after changes of 2.70 m and 3.09 m the grid sat 5.79 m off, 0.39 m from the route on a 3.09 m grid,
    and the 'ideal' lane after turn 540.9 was a phantom one 2.7 m right of the route."""
    n, w = np.zeros(len(q)), np.full(len(q), C.LANE_W)
    starts = [-np.inf] + sorted(a for a, *_ in turns) + [np.inf]
    for a, b, _, off in lcs:
        n += math.copysign(1.0, off) * np.clip((q - a) / max(b - a, 1e-3), 0.0, 1.0)
        r0 = max(t for t in starts if t <= a); r1 = min(t for t in starts if t > a)
        w[(q >= r0) & (q < r1)] = abs(off)
    return n, w


def run(mode="lost", use_j=True, cam_fwd=None, odo_err=ODO_ERR, zone=(ZONE_PRE, ZONE_POST), trace=None, lane_change=True, path=None, lead_m=53.0,
        odo_wheel=False, hint_truth=False, start_m=0.0, stop_m=None, v0=0.0, chain_path=False, yaw_gain=1.0, yaw_true=1.0):
    """R22: chain_path = Junction.chain_path; yaw_true = plant yaw rate / bicycle model (CARLA over-read: odometry yaw
    ~1.06x the GT yaw at full lock -> yaw_true 1/1.06); yaw_gain = planner odo_yaw_gain."""
    pts, _, _ = CR.load_ppt(path or CR.ROUTE9_PATH)               # R15: path=CR.ROUTE_PATH, lead_m=47 -> route_ppt
    rp, n_lead = CR.loop_points(pts, 1, lead_m)
    route = A.RouteFrame(rp)
    turns = CR.route_turns(route)
    P, q = sim_path(route)
    old = C.CAM_FWD
    if cam_fwd:
        C.CAM_FWD = cam_fwd
    try:
        F, L = C.CAM_FWD, C.WHEELBASE
        s0 = float(route.s[n_lead])                                   # start: rear axle at the lap start (stop1)
        i = int((s0 + start_m) / 0.1)                                 # R16 start_m / stop_m: one stretch of the lap
        x, y, psi = P[i, 0], P[i, 1], P[i, 2]
        psi_start = psi
        hints = CR.TurnHints(turns, s0 + start_m + F)
        lcs = CR.route_lane_changes(route, turns) if lane_change else []
        nav = CR.lc_nav_hints(lcs, turns)                              # R16: announced before the next turn
        lc_hints, lc = CR.TurnHints(nav, s0 + start_m + F, geo=False), LC.LaneChange()
        alt = [(na - LC.LS_MAX, b, off) for (na, *_), (a, b, _, off) in zip(nav, lcs)]   # R16: early-change windows
        sh, lw = lane_shift(lcs, q, turns) if lcs else (None, None)
        jn, delta, st_prev, jpsi, odo, v = J.Junction(), 0.0, 0.0, 0.0, 0.0, float(v0)
        jn.chain_path = chain_path
        zones = [(a - zone[0], b + zone[1]) for a, b, _, _ in turns]
        out, states, off_s = [], [], None
        for k in range(int(600 / DT)):
            e, i = KR.lateral(P, x, y, i)
            for w0, w1, off in alt:                                    # R16: between the announcement and the route's
                if w0 <= i * 0.1 <= w1 and sh is not None:             #   shift the target lane is also the bus's lane
                    tgt = (sh[min(int((w1) / 0.1), len(sh) - 1)] - sh[i]) * lw[i]
                    e = min(e, e - tgt, key=abs)
            if i * 0.1 >= q[-1] - 40.0 or (stop_m is not None and i * 0.1 >= s0 + stop_m):
                break
            if abs(e) > OFF_M:                                         # off the road: the run ends here
                off_s = i * 0.1
                break
            cx, cy = x + F * math.cos(psi), y + F * math.sin(psi)
            e_cam, ic = KR.lateral(P, cx, cy, i)
            s_cam = ic * 0.1
            shift = None
            if sh is not None:                                         # R15/R16: the camera sees the lane it is in,
                j = round(e_cam / lw[ic] + sh[ic])                     # lane j at route + (j - n) w
                shift = (sh - j) * lw
            fit = camera_fit(P, cx, cy, psi, ic, shift=shift); conf = 1.0 if fit is not None else 0.0
            inz = any(a <= s_cam <= b for a, b in zones)
            if inz and mode == "lost":
                fit, conf = None, 0.0
            elif inz and mode == "curb" and fit is not None:
                fit = fit + np.array([0.0, 0.0, CURB_M])
            if hint_truth:                                             # diagnostic: hint distance from the true s
                hints.s_est = i * 0.1 + F - v * DT
            hint = hints.step(v, DT)
            lch = lc_hints.step(v, DT)
            if lane_change:                                            # planner order: lane change, then junction
                fit, _ = lc.update(lch, fit, v, odo * odo_err, hold=jn.state in ("TURN", "REACQ"))
                if fit is None:
                    conf = 0.0
            kap, vcap = None, None
            if use_j:
                jpsi += yaw_gain * v * math.tan(delta if odo_wheel else st_prev) / L * DT   # R16 odo_wheel: measured wheel angle
                kap, vcap = jn.update(hint, fit, conf, jpsi, odo * odo_err, lc=lc.state != "IDLE",
                                      lc_dpsi=lc.heading_offset(odo * odo_err))
            if kap is not None:
                cmd = math.atan(L * kap)
            else:
                cmd = pure_pursuit.steer(fit, max(v, 1.0)) if fit is not None else 0.0   # planner: no centre -> 0
            vt = V_CRUISE if vcap is None else min(V_CRUISE, vcap)
            if fit is not None and kap is None:                        # curvature speed limit on the lane fit (A_LAT 1.2)
                kf = abs(2 * fit[0]); vt = min(vt, math.sqrt(1.2 / max(kf, 1e-3)))
            v += float(np.clip(vt - v, -2.0 * DT, A_MAX * DT))
            delta += (cmd - delta) * (1 - math.exp(-DT / TAU))
            st_prev = cmd
            out.append((i * 0.1, e, v)); states.append(jn.state if use_j else "LANE")
            if trace is not None:                                      # (rear-axle s, lat err, heading err deg, state)
                trace.append((round(i * 0.1 - s0, 1), round(e, 2), round(math.degrees(_wrap(psi - P[i, 2])), 1),
                              jn.state if use_j else "LANE", round(math.degrees(jpsi - (psi - psi_start)), 1),
                              round(math.degrees(jn.psi0 - (P[i, 2] - psi_start)), 1)))
            x += v * math.cos(psi) * DT; y += v * math.sin(psi) * DT; psi += yaw_true * v * math.tan(delta) / L * DT; odo += v * DT
    finally:
        C.CAM_FWD = old
    a = np.array(out)
    per = []
    for (z0, z1), (ts, te, kind, deg) in zip(zones, turns):
        m_in = (a[:, 0] >= z0 - F) & (a[:, 0] <= z1)
        m_after = (a[:, 0] > z1) & (a[:, 0] <= z1 + 30.0)
        per.append(dict(s_start=round(ts - s0, 1), kind=kind, deg=deg,
                        max_in=round(float(np.abs(a[m_in, 1]).max()), 2) if m_in.any() else None,
                        max_after=round(float(np.abs(a[m_after, 1]).max()), 2) if m_after.any() else None))
    outside = np.ones(len(a), bool)
    for z0, z1 in zones:
        outside &= ~((a[:, 0] >= z0 - F) & (a[:, 0] <= z1 + 30.0))
    lap = float(a[-1, 0] - s0)
    return dict(mode=mode, junction=use_j, zone=list(zone), cam_fwd=F, odo_err=odo_err, lap_m=round(lap, 1),
                completed=bool(off_s is None and lap > route.s[-1] - s0 - 45.0), t_s=round(len(a) * DT, 1),
                off_at_s=None if off_s is None else round(off_s - s0, 1),
                turns_passed=sum(1 for _, te, _, _ in turns if te + ZONE_POST < a[-1, 0]),
                max_outside=round(float(np.abs(a[outside, 1]).max()), 2) if outside.any() else None, turns=per,
                worst_in=max([p["max_in"] for p in per if p["max_in"] is not None] or [None]),
                worst_after=max([p["max_after"] for p in per if p["max_after"] is not None] or [None]))


PT_PRE, PT_POST = 80.0, 40.0    # R16 per-turn replay: start <= 80 m before the turn (after the previous one), end 40 m after


def per_turn(mode="ideal", zone=(ZONE_PRE, ZONE_POST), cam_fwd=7.751, path=None, lead_m=53.0, **kw):
    """R16: each turn on its own: the bus starts on the route centre at V_CRUISE (LANE state, fresh odometry and
    hints) PT_PRE m before the turn start (or 3 m after the previous turn / lane change ends) and drives to PT_POST m
    after the turn end. The lap replay stops at the first lane departure, so it shows only the first failure; this
    shows every turn. Returns [(turn s from the lap start, kind, deg, passed, max |lat| in the zone)]."""
    pts, _, _ = CR.load_ppt(path or CR.ROUTE9_PATH)
    rp, n_lead = CR.loop_points(pts, 1, lead_m)
    route = A.RouteFrame(rp)
    s0 = float(route.s[n_lead])
    turns = CR.route_turns(route)
    lcs = CR.route_lane_changes(route, turns)
    out = []
    for k, (ts, te, kind, deg) in enumerate(turns):
        st = max(ts - PT_PRE, turns[k - 1][1] + 3.0 if k else s0)
        for a, b, _, _ in lcs:                                         # never start inside a lane-change ramp
            if a - 1.0 <= st <= b + 1.0:
                st = b + 3.0
        r = run(mode, True, cam_fwd=cam_fwd, zone=zone, path=path, lead_m=lead_m, start_m=st - s0,
                stop_m=te + PT_POST - s0, v0=V_CRUISE, **kw)
        t = r["turns"][k]
        out.append((round(ts - s0, 1), kind, deg, r["off_at_s"] is None, t["max_in"]))
    return out


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join("reports", "r14", "route9_replay"))
    a = ap.parse_args(argv)
    res = [run(m, j, cam_fwd=7.751, zone=z) for z in ((ZONE_PRE, ZONE_POST), (15.0, 8.0))
           for m in ("ideal", "lost", "curb") for j in (False, True)]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(note="kinematic replay, not CARLA (CARLA 미검증)", rows=res), open(a.out + ".json", "w", encoding="utf-8"), indent=1)
    for r in res:
        print(r["zone"], r["mode"], "junction" if r["junction"] else "lane-only", "completed", r["completed"],
              "off_at_s", r["off_at_s"], "turns_passed", r["turns_passed"], "/", len(r["turns"]))
        print("   ", [(t["s_start"], t["kind"][0], t["deg"], t["max_in"], t["max_after"]) for t in r["turns"] if t["max_in"] is not None])


if __name__ == "__main__":
    main(sys.argv[1:])
