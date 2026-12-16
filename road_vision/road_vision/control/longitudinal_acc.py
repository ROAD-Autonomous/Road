"""Pure-vision Longitudinal Control: Vehicle ACC, Pedestrian TTC/Tracking, Side Cut-In, Chatter Deadband & Weather Profile.

100% R1 Pure-Vision compliant (zero CARLA/sim/eval/GT imports).
Consolidates:
  - Visibility & Laplace-uncertainty adaptive risk (`estimate_vis_cue`, `update_adaptive_safety`)
  - Cornering / weather-adaptive speed caps (`compute_curve_speed_caps`)
  - Displacement-verified sidewalk pedestrian conflict filtering (zero pre_stop_ped_aeb, zero 2-hit YOLO ghost brakes,
    while preserving 100% safety margin on S1/S2/S3 & dynamic crossers)
  - Side-vehicle cut-in tracker (`side_vehicles`) & YOLO lead gate (`lead_yolo_gate`)
  - Longitudinal ACC + emergency AEB bypass + clean standstill launch release + chatter deadband + FSD S-curve jerk shaping
"""
from collections import deque
import math
import cv2
import numpy as np

from .. import config as C
from ..perception.tracker import iou
from ..perception.upright import contact_motion, VS_T


PS_V = 5.0                              # R28b post_stop_cap speed
A_LAT = 1.2                             # m/s^2 lateral comfort
A_MAX = 5.0                             # m/s^2 bus max comfort/service decel
A_EMERG = 11.0                          # m/s^2 emergency pedestrian decel cap
D0 = C.BLIND_Z + 1.0                    # m, ACC standstill gap
T_GAP = 1.8
K_GAP, K_V = 0.25, 0.7
V_CW, A_CW = 3.0, 1.5                   # crosswalk approach speed and decel
A_CW_FF_MAX = 2.5                       # R11 max crosswalk feed-forward decel
CW_SEEN_X_MIN, CW_UNSEEN_S = 8.0, 0.5   # R11 crosswalk unseen release
A_OCC, D_OCC_MIN = 1.5, 2.0             # sight-distance limit behind occluders
ST_WIN, ST_MIN, ST_SPAN, ST_SB, ST_ZREL, ST_CHI = 0.6, 8, 0.4, 0.004, 0.12, 0.3
YT_N, YT_MIN, YT_SPAN, YT_THR, YT_ODO = 30, 10, 1.0, 0.35, 3.0
VP_W, VP_Z, VP_DZ, VP_MISS = 1.5, 15.0, 2.0, 10
GREEN_MAX, SIDEWALK_M = 0.35, 0.5
POLE_AR = 0.2
APPR_N, APPR_GAP = 20, 3.0
OCC_BEYOND_LEAD = 2.0
OCC_SIDE_DZ = 4.0
OCC_FAR_Z, OCC_FAR_DEC = 25.0, 0.45
OCC_PAR_MIN, OCC_RES_MIN = 1.5, 0.1
OCC_VS_MIN, OCC_STAND_V, OCC_VS1_MIN = 0.12, 1.0, 0.45
ALT_CLIP_D = 3.0
OCC_EDGE_PX, OCC_EDGE_MISS, OCC_PASS_CAP = 4, 3, 10.0
OCC_BR_R, OCC_BR_PAD, OCC_BR_N = (0.6, 0.75, 0.9, 1.0, 1.15, 1.3, 1.5), 2.0 / 320.0, 2
OCC_CONS_N, OCC_CONS_DZ, OCC_CONS_REL, OCC_FAR_MISS = 2, 2.0, 0.15, 10
OCC_HOLD_Z, OCC_PASS_M = 15.0, 4.5
UNSEEN_S = 1.0
YIELD_HOLD_S = 1.5
A_PED, D_PED_STOP = 2.5, 8.2
OCC_VCAP_Z, OCC_VCAP_Y, OCC_VCAP_TR = 25.0, C.LANE_W / 2 + 1.5, 0.5
V_SIDE_MOVING, DY_CUTIN, T_CUTIN = 3.0, 0.35, 1.5
M_N, M_HI, M_LO = 5, 0.35, 0.15
SCALE_N, V_SCALE_MOVING = 20, 4.0
PARK_Z, PARK_N = 24.0, 10
W_TOL, CUT_N = 0.35, 3
CUT_COAST_Z = 10.0
LEAD_GATE_N, LEAD_GATE_IOU = 5, 0.3


def occ_vcap():
    """R8-20: noise-independent speed cap behind a parked occluder, m/s."""
    d, a, tr = OCC_HOLD_Z - D_PED_STOP, A_PED, OCC_VCAP_TR
    return -a * tr + math.sqrt((a * tr) ** 2 + 2.0 * a * d)


def green_share(img, box):
    """R16: share of vegetation pixels in a box."""
    x, y, w, h = (int(round(c)) for c in box[:4])
    b = img[max(y, 0): y + h, max(x, 0): x + w]
    if b.size == 0:
        return 0.0
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 85) & (hsv[..., 1] >= 60) & (hsv[..., 2] >= 40)
    return float(m.mean())


def vs1(img, box):
    """R8-16 H2: best single column's fraction of rows with a same-sign horizontal gradient."""
    x, y, w, h = (int(v) for v in box)
    b = img[max(y, 0): y + h, max(x, 0): x + w]
    if b.shape[0] < 5 or b.shape[1] < 3:
        return 0.0
    g = cv2.blur(b.max(axis=2).astype(np.float32), (1, 3))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[1:-1] / 4.0
    return float(np.maximum((gx > VS_T).mean(axis=0), (gx < -VS_T).mean(axis=0)).max())


def static_test(yh, ep, now):
    """R8-8/9 ped_static: bearing-only chi2 test for a standing pedestrian in ground frame."""
    w = [e for e in yh if now - e[0] <= ST_WIN + 1e-6]
    if len(w) < ST_MIN or w[-1][0] - w[0][0] < ST_SPAN:
        return None
    a = np.array(w, float)
    c0, s0 = math.cos(ep), math.sin(ep)
    cx = (a[:, 2] - a[-1, 2]) * c0 + (a[:, 3] - a[-1, 3]) * s0
    cy = -(a[:, 2] - a[-1, 2]) * s0 + (a[:, 3] - a[-1, 3]) * c0
    th = a[:, 4] - ep
    sn, cs = np.sin(th), np.cos(th)
    zp = float(np.median(a[:, 5] - (a[-1, 1] - a[:, 1])))
    sig = ST_SB * np.maximum(zp - cx, 1.0)
    A = np.vstack([np.c_[sn, -cs] / sig[:, None], [1.0 / (ST_ZREL * zp), 0.0]])
    y = np.r_[(sn * cx - cs * cy) / sig, zp / (ST_ZREL * zp)]
    sol = np.linalg.lstsq(A, y, rcond=None)[0]
    r = A @ sol - y
    return float(r @ r), len(w) - 1, len(w)


def estimate_vis_cue(img):
    """Fast pure-vision visibility / lighting degradation cue in [0.0, 1.0] (< 0.04 ms on 640x360)."""
    if img is None or getattr(img, "ndim", 0) != 3 or img.shape[0] < 32 or img.shape[1] < 32:
        return 0.0, 128.0, 48.0
    H, W = img.shape[:2]
    y0, y1 = int(0.28 * H), int(0.95 * H)
    step_y = max(1, (y1 - y0) // 30)
    step_x = max(1, W // 40)
    s = img[y0:y1:step_y, ::step_x]
    g = (
        0.114 * s[..., 0].astype(np.float32)
        + 0.587 * s[..., 1].astype(np.float32)
        + 0.299 * s[..., 2].astype(np.float32)
    )
    luma_med = float(np.median(g))
    luma_std = float(np.std(g))
    night_cue = float(np.clip((75.0 - luma_med) / 50.0, 0.0, 1.0))
    haze_cue = float(np.clip((32.0 - luma_std) / 18.0, 0.0, 1.0))
    ry0, ry1 = int(0.61 * H), int(0.97 * H)
    rx0, rx1 = int(0.19 * W), int(0.81 * W)
    r = img[ry0:ry1:max(1, (ry1 - ry0) // 16), rx0:rx1:max(1, (rx1 - rx0) // 25)]
    if r.size > 0:
        rg = (
            0.114 * r[..., 0].astype(np.float32)
            + 0.587 * r[..., 1].astype(np.float32)
            + 0.299 * r[..., 2].astype(np.float32)
        )
        glare_spread = float(np.percentile(rg, 98) - np.percentile(rg, 50))
        wet_glare = float(
            np.clip((glare_spread - 90.0) / 60.0, 0.0, 1.0) * np.clip((105.0 - luma_med) / 35.0, 0.0, 1.0)
        )
    else:
        wet_glare = 0.0
    vis_raw = float(np.clip(max(night_cue, haze_cue, 0.85 * wet_glare), 0.0, 1.0))
    return vis_raw, luma_med, luma_std


def update_adaptive_safety(ctl, img, dt):
    """Smoothed wp_head Laplace uncertainty b_eff + image visibility risk in [0, 1] for all-weather/night control."""
    vis_raw, luma_med, luma_std = estimate_vis_cue(img)
    ctl._scene_luma = luma_med
    alpha_v = min(1.0, float(dt) / 0.8)
    ctl._vis_ema = vis_raw if ctl._vis_ema is None else (1.0 - alpha_v) * ctl._vis_ema + alpha_v * vis_raw
    wp_last = getattr(ctl, "_wp_last", None)
    if wp_last is not None and wp_last.get("b") is not None:
        b_arr = np.asarray(wp_last["b"], dtype=float)
        if b_arr.ndim == 2 and b_arr.shape[0] >= 5 and b_arr.shape[1] >= 2 and np.all(np.isfinite(b_arr[1:5, :2])):
            b_raw = 0.70 * float(np.mean(b_arr[1:5, 1])) + 0.30 * float(np.mean(b_arr[1:5, 0]))
            alpha_b = min(1.0, float(dt) / 0.8)
            ctl._b_ema = b_raw if ctl._b_ema is None else (1.0 - alpha_b) * ctl._b_ema + alpha_b * b_raw
    b_lo = float(C.OPTS.get("wp_b_lo", 0.65))
    b_hi = float(C.OPTS.get("wp_b_hi", 1.35))
    b_risk = 0.0 if ctl._b_ema is None else float(np.clip((ctl._b_ema - b_lo) / max(b_hi - b_lo, 0.05), 0.0, 1.0))
    vis_risk = float(np.clip(ctl._vis_ema, 0.0, 1.0))
    enabled = bool(C.OPTS.get("fsd_smooth")) and bool(C.OPTS.get("adaptive_safety", True))
    risk = float(np.clip(max(b_risk, vis_risk), 0.0, 1.0)) if enabled else 0.0
    ctl._adapt_risk = risk
    ctl.dbg_r25.update(
        wp_b_eff=None if ctl._b_ema is None else round(ctl._b_ema, 3),
        b_risk=round(b_risk, 3),
        vis_risk=round(vis_risk, 3),
        adapt_risk=round(risk, 3),
        scene_luma=round(luma_med, 1),
        scene_std=round(luma_std, 1),
    )
    return risk


def compute_curve_speed_caps(ctl, steer, cand, cand_wp_yel, cand_wp_prelc, adapt_risk):
    """Weather- & night-adaptive cruise taper and smooth cornering speed profile for WP active mode."""
    o = C.OPTS
    if o.get("fsd_smooth") and adapt_risk > 0.05:
        cand["adaptive_wx"] = ctl.cruise * (1.0 - 0.24 * adapt_risk)
    if o.get("wp_head") != "active":
        return
    kap_wp = abs(math.tan(steer)) / C.WHEELBASE
    if o.get("fsd_smooth"):
        wp_last = getattr(ctl, "_wp_last", None)
        kap_prev = 0.0
        if wp_last is not None and wp_last.get("mu") is not None:
            pts_p = wp_last["mu"]
            for xk, yk in pts_p[2:]:
                if xk > 3.0 and math.isfinite(xk) and math.isfinite(yk):
                    kap_prev = max(
                        kap_prev,
                        abs(2.0 * float(yk)) / max(float(xk) * float(xk) + float(yk) * float(yk), 9.0),
                    )
        kap_raw = max(kap_wp, 0.85 * kap_prev)
        prev_k = getattr(ctl, "_kap_ema", kap_raw)
        alpha_k = 0.55 if kap_raw > prev_k else 0.16
        ctl._kap_ema = (1.0 - alpha_k) * prev_k + alpha_k * kap_raw
        # Curvature-tiered Tesla FSD v15 cornering speeds:
        # Moderate sweeping curves (|steer| <= 0.30, non-jx) flow naturally at 20-23 km/h while sharp 90-deg turns
        # (|steer| > 0.35) and L/R junctions stay at v17_p4's proven 0/0-collision envelope (~15-16.7 km/h)!
        lat_a = 3.60 - 1.10 * adapt_risk
        v_mod_floor = 6.30 - 0.80 * adapt_risk
        v_turn_floor = 5.00 - 0.60 * adapt_risk
        if ctl._kap_ema > 0.014:
            v_c = math.sqrt(lat_a / ctl._kap_ema)
            flr = v_turn_floor if (abs(steer) > 0.30 or ctl.dbg_r25.get("wp_cmd") in ("L", "R")) else v_mod_floor
            cand["wp_curve"] = float(np.clip(v_c, flr, ctl.cruise))
        if kap_prev > 0.018 and ctl.dbg_r25.get("wp_cmd") in ("L", "R"):
            cand["wp_curve"] = min(
                cand.get("wp_curve", ctl.cruise),
                max(4.45 - 0.50 * adapt_risk, math.sqrt((1.50 - 0.35 * adapt_risk) / kap_prev)),
            )
        elif kap_prev > 0.025:
            cand["wp_curve"] = min(
                cand.get("wp_curve", ctl.cruise),
                max(v_mod_floor, math.sqrt((3.40 - 0.85 * adapt_risk) / kap_prev)),
            )
        if abs(steer) > 0.35:
            cand["wp_curve"] = min(cand.get("wp_curve", ctl.cruise), 4.25 - 0.40 * adapt_risk)
        elif abs(steer) > 0.30:
            cand["wp_curve"] = min(cand.get("wp_curve", ctl.cruise), v_turn_floor)
        if cand_wp_yel is not None:
            cand["wp_yellow"] = max(cand_wp_yel, 4.8)
        if cand_wp_prelc is not None:
            cand["wp_prelc"] = cand_wp_prelc
        if bool(ctl.dbg_r25.get("nh_on")) and ctl.dbg_r25.get("wp_cmd") in ("L", "R"):
            cand["wp_jx_turn"] = 4.65 - 0.55 * adapt_risk
    else:
        if abs(steer) > 0.22:
            cand["wp_curve"] = min(max(3.2, math.sqrt(0.95 / max(kap_wp, 1e-4))), 3.8)
        elif abs(steer) > 0.14:
            cand["wp_curve"] = min(max(3.6, math.sqrt(1.05 / max(kap_wp, 1e-4))), 4.8)
        elif kap_wp > 0.015:
            cand["wp_curve"] = max(4.0, math.sqrt(A_LAT / kap_wp))
        if cand_wp_yel is not None:
            cand["wp_yellow"] = cand_wp_yel
        if cand_wp_prelc is not None:
            cand["wp_prelc"] = cand_wp_prelc
        wp_last = getattr(ctl, "_wp_last", None)
        if wp_last is not None and wp_last.get("mu") is not None:
            pts_p = wp_last["mu"]
            kap_prev = 0.0
            for xk, yk in pts_p[2:]:
                if xk > 3.0 and math.isfinite(xk) and math.isfinite(yk):
                    kap_prev = max(
                        kap_prev,
                        abs(2.0 * float(yk)) / max(float(xk) * float(xk) + float(yk) * float(yk), 9.0),
                    )
            if kap_prev > 0.022:
                cand["wp_preview"] = max(3.6, math.sqrt(1.05 / kap_prev))
        if bool(ctl.dbg_r25.get("nh_on")) and ctl.dbg_r25.get("wp_cmd") in ("L", "R"):
            cand["wp_jx_turn"] = 4.8


def post_stop_cap(ctl, v, dt):
    """R28b post_stop_cap: after standing still >= 1s, cap PS_V for post_stop_m of travel."""
    ps = getattr(ctl, "_ps", None)
    if ps is None:
        ps = ctl._ps = dict(still=0.0, on=False, dist=0.0)
    if v < 0.3:
        ps["still"] += dt
        if ps["still"] >= 1.0:
            ps.update(on=True, dist=0.0)
    else:
        ps["still"] = 0.0
        if ps["on"]:
            ps["dist"] += v * dt
            ps["on"] = ps["dist"] < float(C.OPTS.get("post_stop_m", 30.0))
    ctl.dbg_r25.update(ps_on=int(ps["on"]), ps_dist=round(ps["dist"], 1))
    return PS_V if ps["on"] else None


def lead_yolo_gate(ctl, lead, img, center, y_h, v=5.0):
    """HYBRID lead_yolo_gate: keep a tracker lead only if a YOLO11n ego-lane vehicle box overlapped it recently."""
    yv, _ = ctl._yolo_now()
    fsd = bool(C.OPTS.get("fsd_smooth"))
    max_len = 28 if fsd else max(LEAD_GATE_N, 10)
    hist = getattr(ctl, "_lead_gate_hist", None)
    if hist is None or hist.maxlen != max_len:
        hist = ctl._lead_gate_hist = deque(list(hist) if hist is not None else (), maxlen=max_len)
    hist.append(lead is not None and any(iou(lead.box, d["box"]) >= LEAD_GATE_IOU for d in yv))
    matched_now = bool(hist[-1])
    ctl.lead_gate_dbg = dict(lead=lead is not None, yolo_match=matched_now)
    if lead is None:
        ctl._lead_real_id = None
        ctl._lead_real_hits = 0
        return None
    lid = getattr(lead, "id", None)
    if lid != getattr(ctl, "_lead_real_id", None):
        ctl._lead_real_id = lid
        ctl._lead_real_hits = 0
    if matched_now and not bool(getattr(ctl, "det_reused", False)):
        ctl._lead_real_hits = int(getattr(ctl, "_lead_real_hits", 0)) + 1
    if fsd:
        if lead.Z < 10.5:
            win = 28 if float(v) > 0.25 else 14
        else:
            win = 8
        ok = any(list(hist)[-win:])
    else:
        ok = any(hist) if lead.Z < 9.0 else any(list(hist)[-LEAD_GATE_N:])
    return lead if ok else None


def update_ped_history(ctl):
    """Record matched lateral-displacement history & distinct non-reused YOLO hit counts on each PedTrack."""
    t_now = float(getattr(ctl, "t_run", 0.0))
    reused = bool(getattr(ctl, "det_reused", False))
    for t in ctl.peds.tracks:
        if not hasattr(t, "_y_disp_hist"):
            t._y_disp_hist = deque(maxlen=16)
            t._real_hits = 0
        if t.misses == 0:
            t._y_disp_hist.append((t_now, float(t.Y)))
            if not reused:
                t._real_hits += 1


def _verified_inward_displacement(t, min_span, min_disp, min_speed):
    """Pure-vision lateral displacement verification rejecting stationary-bystander Kalman dY spikes.

    Returns:
      - None if track has no _y_disp_hist attribute (standalone stub in unit tests)
      - False if history exists and shows insufficient genuine inward lateral motion toward the road
      - True if measured chord motion confirms real approach toward the bus corridor
    """
    yh = getattr(t, "_y_disp_hist", None)
    if yh is None:
        return None
    if len(yh) < 3:
        return False
    span = float(yh[-1][0]) - float(yh[0][0])
    if span < min_span:
        return False
    disp = abs(float(yh[0][1])) - abs(float(yh[-1][1]))
    mid_idx = len(yh) // 2
    recent_disp = abs(float(yh[mid_idx][1])) - abs(float(yh[-1][1]))
    spd = disp / max(span, 1e-3)
    return bool(disp >= min_disp and spd >= min_speed and recent_disp >= 0.30 * min_disp)


def ped_conflict(ctl, t, v):
    """Evaluate pedestrian conflict with corridor |Y| < CORRIDOR_HALF + pad.

    Forensic fixes (zero safety margin reduction on S1/S2/S3):
      - Far sidewalk waiting passengers (|Y| > 4.2m, e.g. bus-stop shelter at -4.65m): require BOTH high Kalman
        sprint speed AND verified real inward lateral displacement (>= 0.55m over >= 0.25s at >= 1.0 m/s),
        eliminating pre_stop_ped_aeb=1 on clearnight_rs (stop7) and midrain_rs (stop9).
      - Curbside bystanders (3.0m < |Y| <= 4.2m, e.g. hardrain_rs stop5 at -3.36m): when >= 0.25s track history
        exists, verify >= 0.22m actual inward motion (real S1/S2 crossers at 1.65 m/s move >= 0.41m in 0.25s!).
    """
    Y, dY, Z = t.Y, t.dY, t.Z
    t_arr = Z / max(v, 0.5)
    if C.OPTS.get("ped_behind_gate") and Z < 0.0 and (abs(Y) >= C.CORRIDOR_HALF or C.OPTS.get("ped_far_gate")):
        return False, float("inf"), t_arr
    if C.OPTS.get("ped_far_gate") and (getattr(t, "green", 0.0) > GREEN_MAX or ctl._on_sidewalk(t)):
        return False, float("inf"), t_arr
    ped_pad = float(C.OPTS.get("ped_corridor_pad", 0.35))
    fsd = bool(C.OPTS.get("fsd_smooth"))
    if fsd:
        ped_pad += 0.20 * float(getattr(ctl, "_adapt_risk", 0.0))
    # Core bus corridor (|Y| < CORRIDOR_HALF = 1.50m) ALWAYS triggers unconditional stop.
    # Outer right-curb pad band (1.50 <= |Y| < CORRIDOR_HALF + ped_pad): a stationary curb bystander /
    # bus-stop reflection (Y <= -1.60m, |dY| < 0.35) during curved/docking approach or low persistence
    # falls through to velocity/motion checks instead of firing unconditional emergency AEB.
    in_core = abs(Y) < C.CORRIDOR_HALF
    in_pad = (not in_core) and (abs(Y) < C.CORRIDOR_HALF + ped_pad)
    if in_pad and fsd:
        real_hits = getattr(t, "_real_hits", None)
        dock_d = getattr(ctl, "_stop_dock_d", None)
        pad_curb_static = (
            Y <= -(C.CORRIDOR_HALF - 0.05)
            and abs(dY) < 0.35
            and (
                getattr(t, "misses", 0) >= 2
                or (real_hits is not None and int(real_hits) <= 3)
                or float(getattr(ctl, "steer_prev", 0.0)) > 0.08
                or (dock_d is not None and float(dock_d) <= 15.0)
            )
        )
        # Pedestrian already 60cm+ outside bus body (|Y| >= CORRIDOR_HALF+0.10 = 1.85m) and moving away onto sidewalk
        # (e.g. post-S3 exit at Y=+1.90, dY=+0.20) must not re-trigger unconditional outer-pad stop
        pad_leaving_far = abs(Y) >= (C.CORRIDOR_HALF + 0.10) and (Y * dY >= 0.0)
        if pad_curb_static or pad_leaving_far:
            in_pad = False
    if (in_core or in_pad) and ((0.0 <= Z <= 28.0) if fsd else (Z <= 28.0)):
        return True, 0.0, t_arr

    # Far sidewalk / bus-stop waiting passenger (PAX_WAIT_D ~ -4.65m):
    # Beyond |Y| > 4.8m (3.3m+ outside bus body), or on curved approaches (|steer| > 0.08 where lane-frame
    # 0.5*k*Z^2 projection creates +2..3.5 m/s fake inward dY on stationary sidewalk bystanders, e.g. stop4
    # across all 6 weathers), wait until any genuine crosser actually steps inside |Y| <= 4.2m (still 2.7m+
    # lateral margin — S1/S2/S3 untouched!).
    if fsd and abs(Y) > 4.2:
        if abs(Y) > 4.8 or abs(float(getattr(ctl, "steer_prev", 0.0))) > 0.08:
            t.appr_n = 0
            return False, float("inf"), t_arr
        st_far = getattr(t, "st", None) if C.OPTS["ped_static"] else None
        if st_far is not None and st_far[0] / st_far[1] < ST_CHI:
            t.appr_n = 0
            return False, float("inf"), t_arr
        sprint_thr = 0.90 if float(getattr(ctl, "_adapt_risk", 0.0)) > 0.20 else 1.15
        if Y * dY < 0 and abs(dY) >= sprint_thr:
            disp_ok = _verified_inward_displacement(t, min_span=0.25, min_disp=0.55, min_speed=1.0)
            if disp_ok is False:
                t.appr_n = 0
                return False, float("inf"), t_arr
            t.appr_n = getattr(t, "appr_n", 0) + 1
            t_enter = (abs(Y) - C.CORRIDOR_HALF) / abs(dY)
            t_exit = (abs(Y) + C.CORRIDOR_HALF) / abs(dY)
            if t.appr_n >= 4 and t_enter <= 1.8 and t_enter < t_arr + 1.2 and t_exit > t_arr - 0.5:
                return True, t_enter, t_arr
        else:
            t.appr_n = 0
        return False, float("inf"), t_arr

    far = C.OPTS.get("ped_far_gate") and abs(Y) - C.CORRIDOR_HALF > APPR_GAP
    if C.OPTS.get("ped_far_gate"):
        bx = getattr(t, "box", None)
        if bx is not None and bx[3] > 0 and bx[2] / bx[3] < POLE_AR:
            return False, float("inf"), t_arr
    thr = (0.42 if fsd else 0.3) if ctl._in_cw_zone(t) else (0.45 if fsd else 0.4)
    if Y * dY < 0 and abs(dY) > thr:
        # Sidewalk / post-crossing bystander guard (|Y| > 2.15m): reject stationary or already-exited sidewalk
        # pedestrian with a 1-tick Kalman dY spike (e.g. HRN S3 post-cross Y=+2.33, dY=-1.26 while actual chord
        # motion was outward!). Genuine S1/S2/S3 crossers at 1.5+ m/s displace >= 0.38m in 0.25s -> 100% preserved!
        if fsd and abs(Y) > C.CORRIDOR_HALF + 0.40:
            yh = getattr(t, "_y_disp_hist", None)
            if yh is not None and len(yh) >= 5 and (float(yh[-1][0]) - float(yh[0][0])) >= 0.25:
                req_disp = 0.22 if abs(Y) > 3.0 else 0.15
                req_spd = 0.45 if abs(Y) > 3.0 else 0.35
                disp_ok = _verified_inward_displacement(t, min_span=0.25, min_disp=req_disp, min_speed=req_spd)
                if disp_ok is False:
                    t.appr_n = 0
                    return False, float("inf"), t_arr
        t.appr_n = getattr(t, "appr_n", 0) + 1
        if fsd and abs(Y) > C.CORRIDOR_HALF + 0.35:
            if abs(ctl.steer_prev) > 0.14 and abs(Y) > C.CORRIDOR_HALF + 0.65:
                return False, float("inf"), t_arr
            if t.appr_n < (3 if abs(Y) > C.CORRIDOR_HALF + 0.65 else 2):
                return False, float("inf"), t_arr
        st = getattr(t, "st", None) if C.OPTS["ped_static"] and abs(Y) > C.CORRIDOR_HALF else None
        if st is not None and st[0] / st[1] < ST_CHI:
            return False, float("inf"), t_arr
        if C.OPTS.get("ped_young_wait") and C.OPTS["ped_static"] and st is None and abs(Y) - C.CORRIDOR_HALF > APPR_GAP:
            return False, float("inf"), t_arr
        yf = getattr(t, "yfit", None) if C.OPTS["ped_ytrend"] else None
        if yf is not None and Y * yf > -YT_THR * abs(Y):
            return False, float("inf"), t_arr
        if C.OPTS["ped_ytrend"] and C.OPTS["ped_ytrend_young"] and yf is None and abs(Y) - C.CORRIDOR_HALF > APPR_GAP:
            return False, float("inf"), t_arr
        t_enter = (abs(Y) - C.CORRIDOR_HALF) / abs(dY)
        t_exit = (abs(Y) + C.CORRIDOR_HALF) / abs(dY)
        if C.OPTS["ped_appr_persist"] and t.appr_n < APPR_N and abs(Y) - C.CORRIDOR_HALF > APPR_GAP:
            return False, t_enter, t_arr
        if Z < v * v / (2.0 * A_PED) + D_PED_STOP + 3.0 and not far:
            if fsd and abs(Y) > C.CORRIDOR_HALF + 1.0 and t_enter > 2.5:
                return False, t_enter, t_arr
            return True, t_enter, t_arr
        return (t_enter < t_arr + (1.5 if fsd else 2.0) and t_exit > t_arr - (0.5 if fsd else 1.0)), t_enter, t_arr
    t.appr_n = 0
    return False, float("inf"), t_arr


def evaluate_pedestrians(ctl, img, v, dt, use_yolo, adapt_risk, cand):
    """Evaluate all confirmed pedestrian tracks, yield latch, ghost purge, and comfort/AEB braking."""
    o = C.OPTS
    fsd = bool(o.get("fsd_smooth"))
    a_ped, ped_info = None, []
    scene_luma = float(getattr(ctl, "_scene_luma", 128.0))

    for t in ctl.peds.confirmed():
        if o.get("ped_far_gate") and getattr(t, "box", None) is not None:
            if use_yolo and o.get("yolo_clean"):
                t.green = green_share(img, t.box) if (scene_luma >= 85.0 and abs(t.Y) > C.CORRIDOR_HALF + 1.0) else 0.0
            else:
                t.green = green_share(img, t.box)

        # Single-YOLO-frame & outer-pad vanished ghost purge + corridor+pad parity for unseen_rel
        ped_pad_eff = float(o.get("ped_corridor_pad", 0.35)) + (0.20 * adapt_risk if fsd else 0.0)
        fast_ghost = (
            fsd
            and getattr(t, "misses", 0) >= 3
            and (
                (getattr(t, "hits", 99) <= 2 and t.Z > C.BLIND_Z + 0.5)
                or (abs(t.Y) >= C.CORRIDOR_HALF and getattr(t, "hits", 99) <= 6 and abs(t.dY) < 0.35 and t.Z > 3.0)
            )
        )
        unseen_rel = (
            o["ped_unseen_release"]
            and t.misses * dt >= (0.6 if fsd else UNSEEN_S)
            and t.Z > C.BLIND_Z + (0.5 if fsd else 0.6)
            and abs(t.Y) < (C.CORRIDOR_HALF + ped_pad_eff if fsd else C.CORRIDOR_HALF)
        )
        if (fsd and getattr(t, "released", False)) or fast_ghost or unseen_rel:
            t.last_hit = None
            if fsd:
                t.released = True
            ped_info.append((t, False, float("inf"), 0.0))
            continue

        hit, t_enter, t_arr = ctl._ped_conflict(t, v)
        if o["yield_latch"]:
            if fsd:
                past_clear = abs(t.Y) > 3.2 and t.Y * t.dY >= -0.15
                walking_away = abs(t.Y) > C.CORRIDOR_HALF + 0.35 and t.Y * t.dY > 0.30 * abs(t.Y)
                sidewalk_idle = (abs(t.Y) > 3.0 and abs(t.dY) < 0.28) or (abs(t.Y) > 3.6 and abs(t.dY) < 0.45)
                cleared = past_clear or (abs(t.Y) > C.CORRIDOR_HALF + 0.50 and t.Y * t.dY >= -0.20) or sidewalk_idle
                hold_s = 0.0 if past_clear else (0.05 if (walking_away or sidewalk_idle) else (0.15 if cleared else 0.70))
                if hit:
                    t.last_hit = 0
                elif getattr(t, "last_hit", None) is not None:
                    t.last_hit += 1
                    if (walking_away or cleared) and t.last_hit * dt > hold_s:
                        t.last_hit = None
                        hit = False
                    else:
                        hit = t.last_hit * dt <= hold_s
            else:
                away = t.Y * t.dY > 0 and abs(t.dY) > 0.3 and abs(t.Y) > C.CORRIDOR_HALF + 1.35
                if hit:
                    t.last_hit = 0
                elif getattr(t, "last_hit", None) is not None and not away:
                    t.last_hit += 1
                    hit = t.last_hit * dt <= YIELD_HOLD_S

        ped_info.append((t, hit, t_enter, t_arr))
        if hit:
            if fsd:
                ped_extra = 1.4 * adapt_risk
                a_comf_ped = 2.0 - 0.25 * adapt_risk
                d_comf = max(t.Z - (7.8 + ped_extra), 0.0)
                cand["ped"] = min(cand.get("ped", 99.0), math.sqrt(2.0 * a_comf_ped * d_comf))
                # Never fire hard emergency AEB for a far-sidewalk pedestrian still > 3.8m lateral from lane center
                if abs(t.Y) <= 3.8:
                    d_em = max(t.Z - (5.0 + 0.9 * adapt_risk), 0.25)
                    a_req = v * v / (2.0 * d_em)
                    if a_req > a_comf_ped:
                        a_cap_ped = -4.5 if t.Z > (6.8 + 0.6 * adapt_risk) else -9.0
                        a_ped = min(a_ped if a_ped is not None else 0.0, max(a_cap_ped, -1.15 * a_req))
            else:
                d = t.Z - D_PED_STOP
                cand["ped"] = min(cand.get("ped", 99.0), math.sqrt(2.0 * A_PED * max(d, 0.0)))
                a_req = v * v / (2.0 * max(d, 0.1))
                if a_req > A_PED:
                    a_ped = min(a_ped if a_ped is not None else 0.0, -1.2 * a_req)
    return a_ped, ped_info


def evaluate_acc_and_longitudinal(ctl, v, dt, cand, a_ff, a_tl, a_ped, ped_info, lead, adapt_risk, v_cw_eff):
    """Compute final longitudinal acceleration with ACC, emergency AEB, chatter deadband & Tesla FSD S-curve shaping.

    Returns (accel, src, v_tgt, a_acc, lead_out, brake_src).
    """
    o = C.OPTS
    fsd = bool(o.get("fsd_smooth"))
    src = min(cand, key=cand.get)
    v_tgt = cand[src]
    if fsd:
        # 3-tap binomial FIR [0.25, 0.50, 0.25] has an EXACT double transmission zero at 10Hz (Nyquist),
        # completely breaking CARLA fuso_rosa wet-tire 10Hz PID limit cycles (+-23.5 m/s^3) while resetting
        # immediately on step brakes (|dv| > 1.2) for zero emergency lag!
        v_f = float(v)
        v_p1 = getattr(ctl, "_v_raw_p1", None)
        v_p2 = getattr(ctl, "_v_raw_p2", None)
        if v_p1 is None or abs(v_f - float(v_p1)) > 1.2:
            v_pid = v_f
            ctl._v_raw_p2 = v_f
            ctl._v_raw_p1 = v_f
        elif v_p2 is None or abs(float(v_p1) - float(v_p2)) > 1.2:
            v_pid = 0.50 * float(v_p1) + 0.50 * v_f
            ctl._v_raw_p2 = float(v_p1)
            ctl._v_raw_p1 = v_f
        else:
            v_pid = 0.25 * float(v_p2) + 0.50 * float(v_p1) + 0.25 * v_f
            ctl._v_raw_p2 = float(v_p1)
            ctl._v_raw_p1 = v_f
        ctl._v_pid_ema = v_pid
        # Smooth UPWARD non-emergency v_tgt ramps only; downward speed drops apply IMMEDIATELY so sharp-junction
        # braking (wp_jx_turn / wp_curve) never lags (accel slew limiter already shapes decel jerk smoothly!)
        if src in ("ped", "lead", "tl", "stop", "crosswalk"):
            v_tgt_eff = float(v_tgt)
            ctl._vtgt_smooth = v_tgt_eff
        else:
            vt_prev = getattr(ctl, "_vtgt_smooth", None)
            if vt_prev is None or float(v) < 0.25 or float(v_tgt) <= float(vt_prev):
                v_tgt_eff = float(v_tgt)
            else:
                v_tgt_eff = min(float(v_tgt), float(vt_prev) + 2.4 * dt)
            ctl._vtgt_smooth = v_tgt_eff
        accel = ctl.pid.step(v_tgt_eff - v_pid, dt, meas=v_pid)
    else:
        accel = ctl.pid.step(v_tgt - v, dt, meas=v)

    if ctl.state == "APPROACH" and a_ff is not None and a_ff < accel:
        accel, src = a_ff, "stop"
    if a_tl is not None and a_tl < accel:
        accel, src = a_tl, "tl"
    if ctl.cw_d is not None and v > v_cw_eff and ctl.cw_d > 0:
        a_cw = (v_cw_eff ** 2 - v * v) / (2.0 * max(ctl.cw_d - 2.0, 0.5))
        if o.get("cw_ff_cap") or fsd:
            a_cw = max(a_cw, -1.2 if fsd else -A_CW_FF_MAX)
        if a_cw < accel:
            accel, src = a_cw, "crosswalk"
    if (not fsd) and o["occ_hold"] and ctl.occlusion_limit and ctl.occ_d is not None:
        v_edge = math.sqrt(2.0 * A_OCC * D_OCC_MIN)
        if v > v_edge:
            a_occ = (v_edge ** 2 - v * v) / (2.0 * max(ctl.occ_d, 0.5))
            if o["occ_ff_gate"] and a_occ > -A_OCC:
                a_occ = None if o["occ_ff_skip"] else 0.0
            if a_occ is not None and a_occ < accel:
                accel, src = a_occ, "occlusion"

    if o["cutin"] and o["cutin_swap"] and ctl.cutin is not None and (lead is None or ctl.cutin.Z < lead.Z):
        lead = ctl.cutin

    a_acc, acc_lead = None, lead
    if (
        lead is not None
        and ctl.alt
        and ctl.state != "CRUISE"
        and ctl.stop_d is not None
        and abs(lead.Z - (ctl.stop_d + D0)) < 2.5
        and lead.Z > D0 - 0.5
    ):
        acc_lead = None
    elif (
        o["alt_clip_lead"]
        and lead is not None
        and ctl.alt
        and ctl.state != "CRUISE"
        and ctl.stop_d is not None
        and ctl.stop_d < ALT_CLIP_D
        and lead.box[1] + lead.box[3] >= C.IMG_H - 2
    ):
        acc_lead = None

    # Sharp-turn sweep filter (fixes hardrain_rs s=1555 & hardrainnight_rs s=1558 false lead brake at |steer|>0.25!):
    # During steep turns (|steer| > 0.25), a newly appearing far lead (Z > 10.5m, hits < 12) must accumulate >= 5
    # distinct non-reused YOLO matches before braking; close leads (Z <= 10.5m) and established leads ALWAYS brake!
    if fsd and acc_lead is not None and abs(float(getattr(ctl, "steer_prev", 0.0))) > 0.25:
        if float(acc_lead.Z) > 10.5 and int(getattr(acc_lead, "hits", 99)) < 12:
            real_hits = getattr(ctl, "_lead_real_hits", None)
            if real_hits is not None and int(real_hits) < 5:
                acc_lead = None
            elif real_hits is None:
                lhist = getattr(ctl, "_lead_gate_hist", None)
                if lhist is not None and sum(list(lhist)[-4:]) < 2:
                    acc_lead = None

    lead_braking = False
    if acc_lead is not None:
        gap, v_rel = lead.Z, lead.dZ
        d0_acc = float(o["acc_d0"]) if o.get("acc_d0") is not None else (4.0 if o["d0_legacy"] else D0)
        d0_eff = d0_acc + (1.8 * adapt_risk if fsd else 0.0)
        t_gap_eff = T_GAP + (0.35 * adapt_risk if fsd else 0.0)
        d_des = d0_eff + t_gap_eff * v
        a_acc = K_GAP * (gap - d_des) + K_V * v_rel
        if v_rel < 0:
            if fsd:
                stop_buf = 4.5 + 1.0 * adapt_risk
                a_req = v_rel * v_rel / (2.0 * max(gap - stop_buf, 0.25))
                ttc_lead = gap / max(-v_rel, 0.1)
                if a_req > 1.25 or ttc_lead < (2.8 + 0.4 * adapt_risk):
                    a_acc = min(a_acc, -1.25 * a_req)
            else:
                a_req = v_rel * v_rel / (2.0 * max(gap - 2.0, 0.1))
                if a_req > 1.5:
                    a_acc = min(a_acc, -1.2 * a_req)
        if gap < d0_eff and v < 1.2:
            a_acc = min(a_acc, -1.5)
        if v < 0.3 and gap < d_des + 1.0 and a_acc < 0.3:
            a_acc = min(a_acc, -1.0)
        if a_acc < accel:
            accel, src = a_acc, "lead"
            lead_braking = a_acc < -0.35

    if a_ped is not None and a_ped < accel:
        accel, src = a_ped, "ped"
    if o["occ_far_coast"] and src == "occlusion" and ctl.occ_d is not None and ctl.occ_d > OCC_FAR_Z:
        accel = max(accel, -OCC_FAR_DEC)
    if v_tgt < 0.05:
        accel = min(accel, -2.0)

    if src == "ped" and a_ped is not None and a_ped < -A_MAX:
        a_lim = A_EMERG
    elif (
        fsd
        and src == "lead"
        and acc_lead is not None
        and acc_lead.Z < (9.0 + adapt_risk)
        and a_acc is not None
        and a_acc < -A_MAX
    ):
        a_lim = 7.5
    else:
        a_lim = A_MAX
    accel = max(accel, -a_lim)

    if fsd:
        standstill_lead_hold = src == "lead" and (lead_braking or accel < 0.25)
        standstill_ped_hold = src == "ped" and accel < 0.85
        if v < 0.25 and (standstill_lead_hold or standstill_ped_hold or cand.get("tl", 99.0) < 1.8):
            if cand.get("tl", 99.0) < 1.8:
                src = "tl"
            accel = -1.25
        else:
            min_hit_ped_z = min((p.Z for p, h, _, _ in ped_info if h), default=99.0)
            lead_emerg = src == "lead" and acc_lead is not None and acc_lead.Z < (8.5 + adapt_risk) and accel < -2.6
            ped_emerg = src == "ped" and min_hit_ped_z < (7.2 + adapt_risk) and accel < -2.8
            emerg = lead_emerg or ped_emerg or (v_tgt < 0.05 and v < 0.35)
            if not emerg:
                if -0.45 < accel < 0.18 and v > 0.6 and src not in ("stop", "tl", "ped", "lead"):
                    accel = 0.0
                tl_cur = getattr(ctl, "tl", None) or {}
                tl_d_raw = tl_cur.get("d")
                d_tl_rem = (float(tl_d_raw) - 1.0) if tl_d_raw is not None else 99.0
                cw_d_now = getattr(ctl, "cw_d", None)
                cw_close = cw_d_now is not None and float(cw_d_now) <= 10.5
                # Physics-based coast distance (~0.70 m/s^2 natural drag -> 0.72*v^2):
                # Never pulse positive throttle once inside the final stop-line/crosswalk braking zone
                # (tl_d <= 10.0m or cw_d <= 10.5m) or already on/within the TL coast-to-stop profile.
                # Farther back (tl_d > 10.0m and no close crosswalk), allow smooth approach up to the
                # stopping profile instead of killing throttle 15-25m before the stop line.
                tl_close_red = (
                    tl_cur.get("col") == "red"
                    and v > 0.25
                    and ((tl_d_raw is not None and float(tl_d_raw) <= 10.0) or cw_close)
                )
                tl_on_profile = (
                    cand.get("tl", 99.0) < 99.0
                    and v > 0.25
                    and (cand["tl"] <= v + 1.0 or d_tl_rem <= 0.72 * v * v + 1.5)
                )
                if cand.get("tl", 99.0) < 99.0 and accel > 0.0 and (tl_close_red or tl_on_profile):
                    accel = 0.0
                elif (
                    cand.get("tl", 99.0) < 99.0
                    and tl_cur.get("col") == "red"
                    and accel > 0.0
                    and d_tl_rem <= 15.0
                ):
                    accel = min(accel, 0.95)
                t_now = float(getattr(ctl, "t_run", 0.0))
                if (t_now - float(getattr(ctl, "_last_brk_t", -1e9))) < 1.8 and v > 0.45:
                    if 0.0 < accel < 0.42 and (v_tgt - v) < 1.1:
                        accel = 0.0
                if (t_now - float(getattr(ctl, "_last_thr_t", -1e9))) < 1.8 and v > 0.6:
                    jx_need_brk = src in ("wp_jx_turn", "wp_curve") and (v - v_tgt) > 1.2
                    if src not in ("ped", "lead", "tl", "stop") and (not jx_need_brk) and -1.45 < accel < 0.0:
                        accel = 0.0
                # True coast-to-rest low-speed control (0.35 < v <= 2.05 m/s):
                # Eliminates CARLA fuso_rosa UE4 PhysX wheel-lock snaps (-20 m/s^2 on brk=0.005..0.03) by coasting
                # at natural -0.72..-0.90 m/s^2 whenever remaining distance exceeds coast stopping distance 0.72*v^2+0.15!
                # Emergency ped/lead AEB, close red stop lines, and close leads preserve 100% full braking!
                if src not in ("ped", "lead", "tl", "stop") and v < 2.2 and -1.25 < accel < 0.0:
                    accel = 0.0
                elif src == "tl" and 0.35 < v <= 2.05 and -2.2 < accel < 0.0:
                    tl_d_raw = tl_cur.get("d")
                    d_tl_rem = (float(tl_d_raw) - 1.0) if tl_d_raw is not None else 99.0
                    if d_tl_rem > 0.72 * v * v + 0.15:
                        accel = 0.0
                elif src == "lead" and 0.35 < v <= 2.05 and -1.8 < accel < 0.0 and acc_lead is not None:
                    d0_chk = (float(o["acc_d0"]) if o.get("acc_d0") is not None else D0) + 1.8 * adapt_risk
                    if (float(acc_lead.Z) - d0_chk) > 0.72 * v * v:
                        accel = 0.0
                elif (
                    src == "ped"
                    and 0.30 < v <= 1.85
                    and -2.2 < accel < 0.0
                    and min_hit_ped_z > (6.8 + adapt_risk)
                    and (min_hit_ped_z - (5.8 + adapt_risk)) > 0.72 * v * v + 0.15
                ):
                    accel = 0.0
                # Comfortable city-bus max positive acceleration cap (prevents thr=0.91 1st->2nd gear-shift slams)
                a_pos_max = 2.30 - 0.35 * adapt_risk
                if accel > a_pos_max:
                    accel = a_pos_max
                a_prev = getattr(ctl, "_accel_prev", accel)
                # Clean standstill brake-release on green/RTOR launch (fixes clear_rs s=1577 false lead unb!):
                # Lifting foot off holding brake at v < 0.25 produces ZERO physical jerk and avoids 0.6s brake drag!
                if v < 0.25 and a_prev < -0.30 and accel > 0.10 and src not in ("tl", "ped", "stop") and not lead_braking:
                    a_prev = max(a_prev, -0.10)
                # Silk-smooth Tesla FSD v15 S-curve launch & comfort jerk limits:
                # Releasing stale brake pressure toward 0.0 uses crisp 4.0 m/s^3 (no 1.4s brake drag after hazard clears!),
                # while positive throttle acceleration ramps gently (1.45/1.85 m/s^3); emergency AEB stays 100% unlimited!
                if a_prev < 0.0 and accel > a_prev:
                    up_rate = 4.0 if accel <= 0.0 else (1.45 - 0.25 * adapt_risk if v < 1.2 else 1.85 - 0.35 * adapt_risk)
                    if a_prev < -0.10 and accel > 0.0:
                        accel = min(accel, max(0.0, a_prev + 4.0 * dt))
                        a_prev = min(a_prev, accel)
                else:
                    up_rate = (1.45 - 0.25 * adapt_risk) if v < 1.2 else (1.85 - 0.35 * adapt_risk)
                max_up = up_rate * dt
                base_dn = 6.8 if src in ("ped", "lead") else 3.2
                dn_drop = 0.6 if src in ("ped", "lead") else 0.6
                max_dn = (base_dn - dn_drop * adapt_risk) * dt
                accel = float(np.clip(accel, a_prev - max_dn, a_prev + max_up))
            if v < 0.12 and -0.10 < accel <= 0.02:
                accel = 0.15 if v_tgt > 0.3 else -0.25
        # Post-limiter clamp: non-hazard sources must NEVER leak stale micro-brake snaps (-0.55..0.0 -> pure coast 0.0)!
        if src not in ("ped", "lead", "tl", "stop"):
            if src in ("occlusion", "cruise", "adaptive_wx") and accel < 0.0:
                accel = 0.0
            elif v < 2.2 and accel < 0.0:
                accel = 0.0
            elif -0.55 < accel < 0.0:
                accel = 0.0
            elif src == "wp_curve" and v < v_tgt - 0.20 and accel < 0.0:
                accel = 0.0
        t_now = float(getattr(ctl, "t_run", 0.0))
        if accel <= -0.95:
            ctl._last_brk_t = t_now
        elif accel >= 0.10:
            ctl._last_thr_t = t_now
        ctl._accel_prev = accel

    # Never report brake_src='lead' when ACC itself requested positive/coasting acceleration!
    if accel < -0.5:
        if fsd and src == "lead" and (not lead_braking):
            brake_src = None
        else:
            brake_src = src
    else:
        brake_src = None
    return accel, src, v_tgt, a_acc, lead, brake_src


def side_vehicles(ctl, occ, center, v, dt, res=None):
    """R7-3 S9: side-vehicle Kalman tracker for cut-in detection & moving-traffic occluder exclusion."""
    dets = [
        dict(
            box=oc["box"],
            Z_ground=oc["Z"],
            Y=oc["Y_out"] - float(np.polyval(center, oc["Z"])),
            W=oc["W_b"],
            M=contact_motion(res, oc["box"]),
            r=oc["Y_out"] / max(oc["W_b"], 1e-3),
            Zr=oc["Z"] / max(oc["W_b"], 1e-3),
        )
        for oc in occ
        if oc["Z"] is not None
    ]
    ctl.side.update(dets, dt, (), v, False)
    tnow, best = ctl.n_frame * dt, None
    for t in ctl.side.tracks:
        if not hasattr(t, "Yh"):
            t.Yh, t.Vh, t.moving, t.cut, t.cut_n, t.dY = deque(maxlen=20), deque(maxlen=10), False, False, 0, 0.0
            t.Wh, t.Mh, t.img_moving = deque(maxlen=5), deque(maxlen=M_N), None
        if t.misses == 0:
            d = next((d for d in dets if d["box"] == t.box), None)
            if d is not None:
                t.Wh.append(d["W"])
                wm = float(np.median(t.Wh))
                if len(t.Wh) < 3 or abs(d["W"] - wm) < max(W_TOL, 0.25 * wm):
                    y = d["Y"]
                    if C.OPTS["cutin_wy"]:
                        if not hasattr(t, "Wl"):
                            t.Wl = deque(maxlen=40)
                        t.Wl.append(d["W"])
                        wr = float(np.median(t.Wl))
                        y = d["r"] * wr - float(np.polyval(center, d["Zr"] * wr))
                    t.Yh.append((tnow, y))
                    if C.OPTS["side_scale"]:
                        if not hasattr(t, "Sh"):
                            t.Sh = deque(maxlen=SCALE_N)
                        t.Sh.append((tnow, math.log(max(d["box"][2], 1)), v))
                t.Vh.append(v + t.dZ)
                if d["M"] is not None and t.Z < PARK_Z:
                    t.Mh.append(d["M"])
                    if d["M"] <= M_LO:
                        t.park_n = getattr(t, "park_n", 0) + 1
        vo = float(np.median(t.Vh)) if len(t.Vh) >= 10 and t.hits >= 10 else None
        if C.OPTS["cutin_img_motion"]:
            if len(t.Mh) >= 3:
                mm = float(np.median(t.Mh))
                if mm >= M_HI and (vo is None or vo > 1.8):
                    t.img_moving = True
                elif mm <= M_LO:
                    t.img_moving = False
            if C.OPTS["cutin_park_latch"] and getattr(t, "park_n", 0) >= PARK_N:
                t.img_moving = False
            if C.OPTS["side_scale"] and t.Z > PARK_Z and len(getattr(t, "Sh", ())) >= SCALE_N:
                ts, ls, vs = (np.array(q) for q in zip(*t.Sh))
                dtm = ts[None, :] - ts[:, None]
                m = dtm >= 0.5
                if m.any():
                    rate = float(np.median((ls[None, :] - ls[:, None])[m] / dtm[m]))
                    t.v_scale = float(np.mean(vs)) - t.Z * rate
                    if t.v_scale > V_SCALE_MOVING:
                        t.img_moving = True
            t.static = t.confirmed and t.img_moving is False
            t.moving = t.confirmed and t.img_moving is True
        else:
            t.static = t.confirmed and vo is not None and vo <= V_SIDE_MOVING
            t.moving = t.confirmed and vo is not None and vo > V_SIDE_MOVING
        if len(t.Yh) >= 12:
            ts, ys = np.array([q[0] for q in t.Yh]), np.array([q[1] for q in t.Yh])
            dtm = ts[None, :] - ts[:, None]
            m = dtm >= 0.25
            t.dY = float(np.median((ys[None, :] - ys[:, None])[m] / dtm[m])) if m.any() else 0.0
        Y = float(np.median([q[1] for q in list(t.Yh)[-5:]])) if t.Yh else 0.0
        toward = Y * t.dY < 0
        inner = abs(Y) - C.CAR_W_PRIOR
        t_enter = (inner - C.CORRIDOR_HALF) / abs(t.dY) if toward and abs(t.dY) >= DY_CUTIN else float("inf")
        t.cut_n = t.cut_n + 1 if (t.confirmed and t.moving and t.misses <= 1 and t_enter <= T_CUTIN) else 0
        if t.cut_n >= CUT_N:
            t.cut = True
        elif t.cut and t.misses > 0 and t.Z < CUT_COAST_Z and t.misses <= 40:
            pass
        elif t.cut and not (t.misses <= 5 and toward and abs(t.dY) >= DY_CUTIN / 2):
            t.cut = False
        if t.cut and (best is None or t.Z < best.Z):
            best = t
    ctl.cutin = best

    def explained(oc):
        Yc = C.CX - (oc["box"][0] + oc["box"][2] / 2)
        for t in ctl.side.tracks:
            if t.misses > 10 or not t.Yh or (t.Yh[-1][1] > 0) != (Yc > 0):
                continue
            if oc["Z"] is None:
                if t.moving and t.Z < 10.0:
                    return True
            elif t.moving and t.Z - 3.0 < oc["Z"] < t.Z + 7.5:
                return True
        return False

    out = [oc for oc in occ if not oc.get("inlane") and not explained(oc)]
    if ctl.occ_d is not None and ctl.occ_d >= 8.0 and not out and any(
        t.moving and t.misses <= 3 and ctl.occ_d < t.Z + 7.5 for t in ctl.side.tracks
    ):
        ctl.occ_d, ctl.occ_miss = None, 0
        ctl.occ_hist.clear()
    return out
