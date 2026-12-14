"""Pure-vision Lateral Pose Filter, Inequality-Constrained Drivable-Corridor Guard, and Turn Discipline.

100% R1 Pure-Vision compliant (zero CARLA/sim/eval/GT imports).
Consolidates:
  - `_filter_lat_head`: uncertainty-weighted, innovation-gated, kinematic & aux_seg cross-checked lateral pose filter
  - `aux_corridor_guard`: unified drivable-corridor inequality-constrained steering projection (yellow left-bound +
    asphalt right-bound + glare dampening), replacing ad-hoc overlapping guards
  - `compute_wp_active_steer`: unified WP-active steering arbitration with Korean traffic-law straight stop-line
    discipline (both L & R), smooth RTOR/green pull-out, progressive wide-boulevard left-turn envelope, right-turn
    commitment & post-90-deg exit unwind, and Tesla FSD v15 steering-rate shaping
  - Legacy non-WP lateral helpers (yellow_rule, hold_right, freespace, lat_filter, lat_ref)
"""
import math
import time
import numpy as np

from .. import config as C
from . import junction
from ..perception import centerline


FS_V = 3.0                              # R25: m/s cap while freespace_guard distrusts the lane fit
FS_REC_V, FS_REC_HOLD_S = 1.5, 1.0      # R26 fs_recover: creep cap, distrust latch after guard clears
FS_ESC_V, FS_ESC_FRAC = 1.0, 0.30       # R26 fs_recover escalation after fs_stop_cap s of guard stop
FS_LANE_N, FS_LANE_TH, FS_LANE_V = 3, 0.20, 3.0
ANCHOR_CONF, ANCHOR_BAND = 0.9, 1.5
ANCHOR_MAX_S = 10.0
YEL_LEFT_MIN = -1.0                     # R28: yellow lines further right than this are grass
YEL_POST_M, YEL_TOL, YEL_N, YEL_V = 60.0, 0.5, 3, 4.0
K_BND, BND_MAX, BND_YMAX = 0.03, 0.03, 4.0
LF_HOLD_SD, LF_HOLD_V, LF_K_PSI = 1.5, 2.5, 1.0
LF30_HOLD_SD, LF30_MID_V = 2.0, 4.0


def slew_step(applied, cmd, rate, dt):
    """R24: the steering the wheel reaches in dt when it moves toward cmd at most rate rad/s."""
    return applied + max(-rate * dt, min(rate * dt, cmd - applied))


def yellow_left(yl):
    """R28: keep a detected yellow line only if it is not clearly right of the bus (y8 >= YEL_LEFT_MIN)."""
    return None if yl is None or yl["y8"] < YEL_LEFT_MIN else yl


def filter_lat_head(ctl, lh, v, dt, in_jx, wp_in_turn, d_right_near):
    """Pure-vision uncertainty-weighted, innovation/slew-rate-gated, kinematic & aux_seg-crosschecked lh_e filter.
    Rejects wet-night road glare spikes so a hallucinated positive lh_e can never command rightward steering into
    a curb or parked roadside car."""
    if lh is None:
        return None, 0.0, False
    e_raw = float(lh.get("e", 0.0))
    psi_raw = float(lh.get("psi", 0.0))
    sd = float(lh.get("sd_e", 0.05))
    if not (math.isfinite(e_raw) and math.isfinite(psi_raw) and math.isfinite(sd)):
        return None, 0.0, True
    t_now = float(getattr(ctl, "t_run", 0.0))
    sd_lo = float(C.OPTS.get("lh_sd_lo", 0.075))
    sd_hi = float(C.OPTS.get("lh_sd_hi", 0.16))
    w_sd = float(np.clip((sd_hi - sd) / max(sd_hi - sd_lo, 0.02), 0.0, 1.0))
    glare_rej = False
    stale = (ctl._lh_filt_e is None) or ((t_now - float(getattr(ctl, "_lh_filt_t", -1e9))) > 1.0)
    if stale:
        max_init_e = 1.65 if (d_right_near is None or d_right_near >= 2.05) else 1.25
        if w_sd >= 0.85 and abs(e_raw) <= max_init_e:
            ctl._lh_filt_e, ctl._lh_filt_psi = e_raw, psi_raw
        else:
            ctl._lh_filt_e, ctl._lh_filt_psi = 0.0, 0.0
            if w_sd < 0.85:
                glare_rej = True
    else:
        max_step = max(0.08, (max(float(v), 0.0) * 0.45 + 0.80) * max(float(dt), 1e-3))
        innov = e_raw - ctl._lh_filt_e
        if w_sd <= 0.05:
            ctl._lh_filt_e *= 0.90
            ctl._lh_filt_psi *= 0.90
            glare_rej = True
        else:
            if (not in_jx) and (not wp_in_turn):
                if ctl.steer_prev < -0.09 and innov > 0.08:
                    innov = 0.0
                    w_sd *= 0.25
                    glare_rej = True
                elif ctl.steer_prev > 0.09 and innov < -0.08:
                    innov = 0.0
                    w_sd *= 0.25
                    glare_rej = True
            if abs(innov) > 3.0 * max_step and (sd > 0.065 or abs(e_raw) > 0.85):
                ctl._lh_filt_e *= 0.92
                ctl._lh_filt_psi *= 0.92
                w_sd *= 0.20
                glare_rej = True
            else:
                step_e = float(np.clip(innov, -max_step, max_step))
                alpha_e = 0.35 + 0.45 * w_sd
                ctl._lh_filt_e = ctl._lh_filt_e + alpha_e * step_e
                psi_step = float(np.clip(psi_raw - ctl._lh_filt_psi, -0.08, 0.08))
                ctl._lh_filt_psi = ctl._lh_filt_psi + alpha_e * psi_step
    ctl._lh_filt_t = t_now
    e_eff = float(ctl._lh_filt_e)
    if d_right_near is not None and d_right_near < 2.05 and e_eff > 0.15:
        if d_right_near < 1.65:
            glare_rej = True
        e_eff = min(0.0, e_eff)
    ctl.dbg_r25.update(
        lh_e_filt=round(e_eff, 3),
        lh_w_sd=round(w_sd, 3),
        lh_glare_rej=int(glare_rej),
    )
    out = dict(lh, e=e_eff, psi=float(ctl._lh_filt_psi), w_sd=w_sd)
    return out, w_sd, glare_rej


def _left_yellow_curvature_ub(yl):
    """Upper curvature inequality bound k <= k_ub keeping bus left side right of yellow centerline at X=8m."""
    if yl is None:
        return float("inf")
    return (float(yl["y8"]) - 0.15 - C.BUS_HALF_W) / 32.0


def aux_corridor_guard(ctl, target_st, wp_last, in_jx, wp_in_turn, v, yl, lh_sd, wp_cmd="S"):
    """Unified pure-vision aux_seg drivable-corridor inequality-constrained steering projector (< 0.08 ms/tick).

    Enforces two explicit inequality constraints on curvature k = tan(steer) / WHEELBASE:
      - Left bound:  k <= k_ub(yl)  (bus left edge right of yellow centerline)
      - Right bound: k >= k_lb(driv, d_right_near)  (corridor stays on drivable asphalt, clear of right curb/cars)
    while NEVER flattening an active 90-deg right turn below 72% curvature and NEVER dampening leftward curb escape.
    """
    ctl.dbg_r25["aux_guard"] = 0
    if wp_last is None or wp_last.get("driv_mask") is None or float(v) <= 0.4:
        return target_st
    from ..perception import freespace as FS

    driv = wp_last["driv_mask"]
    d8 = wp_last.get("d8_aux")
    d10 = wp_last.get("d10_aux")
    vals = [x for x in (d8, d10) if x is not None]
    d_right_near = min(vals) if vals else None
    k_cmd = math.tan(target_st) / C.WHEELBASE
    f_cmd = FS.corridor(driv, k_cmd)
    k_ub = _left_yellow_curvature_ub(yl)

    def _yl_ok(k):
        return k <= k_ub

    # Constraint 1: Non-turn right-edge / parked-car plunge inequality (k >= k_safe)
    if target_st < -0.025 and (not wp_in_turn) and (not (in_jx and wp_cmd == "R")):
        tight_right = d_right_near is not None and d_right_near < 1.65
        off_road_right = f_cmd < 0.72 and (d10 is None or d10 < 4.5)
        unc_right = lh_sd is not None and lh_sd > 0.13 and (d10 is None or d10 < 3.5) and f_cmd < 0.85
        if tight_right or off_road_right or unc_right:
            cands = [0.5 * k_cmd, 0.2 * k_cmd, 0.0, 0.015, 0.030]
            ok_cands = [k for k in cands if _yl_ok(k)] or [0.0]
            scored = [(FS.corridor(driv, k), k) for k in ok_cands]
            f_best, k_best = max(scored, key=lambda item: item[0] - 0.08 * abs(item[1]))
            if d_right_near is not None and d_right_near < 1.50 and k_best < 0.0 and _yl_ok(0.0):
                f_zero = FS.corridor(driv, 0.0)
                if f_zero >= 0.55:
                    k_best, f_best = 0.0, f_zero
            if f_best >= f_cmd + 0.08 or (d_right_near is not None and d_right_near < 1.60):
                st_safe = math.atan(C.WHEELBASE * k_best)
                if st_safe > target_st:
                    target_st = st_safe
                    ctl.dbg_r25["aux_guard"] = 1
                    k_cmd = math.tan(target_st) / C.WHEELBASE
                    f_cmd = FS.corridor(driv, k_cmd)

    # Constraint 1b: Non-turn curve/straight outer-right parked-car / shoulder encroachment clearance
    # On sweeping left curves or straights (target_st >= -0.025, e.g. NE curve s=1047..1058m parked Mustang),
    # Constraint 1 above does not trigger because target_st is non-negative. When aux_seg shows the commanded
    # curved corridor clipping a right-edge obstacle/curb, project leftward by the minimum curvature delta +dk
    # within the yellow-centerline bound _yl_ok(k) that restores clean corridor clearance (never pushing left
    # if the left edge is the tight side!).
    dock_d_cur = getattr(ctl, "_stop_dock_d", None)
    f_curve_thr = 0.74 if (dock_d_cur is not None and float(dock_d_cur) <= 12.0) else 0.86
    if (
        target_st >= -0.025
        and abs(target_st) <= 0.28
        and (not wp_in_turn)
        and (not in_jx)
        and f_cmd < f_curve_thr
    ):
        d_rc8 = FS.d_right(driv, k_cmd, X=8.0)
        d_rc10 = FS.d_right(driv, k_cmd, X=10.0)
        right_pinch = (
            (d_rc8 is None or d_rc8 < 1.45)
            or (d_rc10 is None or d_rc10 < 1.45)
            or (d_right_near is None or d_right_near < 1.25)
        )
        if right_pinch:
            f_right = FS.corridor(driv, k_cmd - 0.008)
            left_cands = [k_cmd + dk for dk in (0.004, 0.008, 0.012, 0.016, 0.020, 0.024) if _yl_ok(k_cmd + dk)]
            if left_cands:
                scored_l = [(FS.corridor(driv, k), k) for k in left_cands]
                f_best, k_best = max(scored_l, key=lambda item: item[0] - 0.02 * (item[1] - k_cmd))
                if f_best >= f_cmd + 0.06 and f_best >= f_right + 0.04:
                    f_goal = min(0.92, f_best - 0.02)
                    k_pick = k_best
                    for fc, kc in scored_l:
                        if fc >= f_goal:
                            k_pick = kc
                            break
                    st_safe = min(0.40, target_st + 0.075, math.atan(C.WHEELBASE * k_pick))
                    if st_safe > target_st + 1e-4:
                        target_st = st_safe
                        ctl.dbg_r25["aux_guard"] = 4
                        k_cmd = math.tan(target_st) / C.WHEELBASE
                        f_cmd = FS.corridor(driv, k_cmd)

    # Constraint 2: Active right-turn inside-curb gentle widening (preserves >= 72% curvature)
    if target_st < -0.18:
        d_rc = FS.d_right(driv, k_cmd, X=7.0)
        glare_hi = lh_sd is not None and lh_sd > 0.14
        pinch_thr = 1.10 if glare_hi else 0.95
        curb_pinch = (d_rc is not None and d_rc < pinch_thr) or (
            d_rc is None and d_right_near is not None and d_right_near < pinch_thr
        )
        if curb_pinch and f_cmd < 0.55:
            wider = [0.85 * k_cmd, 0.72 * k_cmd]
            chosen = None
            best_f, best_k = f_cmd, k_cmd
            for kw in wider:
                if not _yl_ok(kw):
                    continue
                fw = FS.corridor(driv, kw)
                dw = FS.d_right(driv, kw, X=7.0)
                if fw > best_f:
                    best_f, best_k = fw, kw
                if fw >= max(0.72, f_cmd + 0.14) and (dw is None or dw >= 1.15):
                    chosen = kw
                    break
            k_use = chosen if chosen is not None else (best_k if best_f >= f_cmd + 0.08 else None)
            if k_use is not None:
                st_w = math.atan(C.WHEELBASE * k_use)
                if st_w > target_st:
                    target_st = st_w
                    ctl.dbg_r25["aux_guard"] = 2

    # Constraint 3: High glare uncertainty straight-road dampener (never dampens leftward curb escape)
    curb_escape_left = (target_st > 0.0) and (d_right_near is None or d_right_near < 1.85)
    if (
        ctl.dbg_r25["aux_guard"] == 0
        and (not curb_escape_left)
        and lh_sd is not None
        and lh_sd > 0.14
        and (not wp_in_turn)
        and (d10 is None or d10 < 4.0)
        and abs(target_st) > 0.06
    ):
        w_damp = float(np.clip((0.28 - lh_sd) / 0.14, 0.25, 1.0))
        target_st = target_st * w_damp
        ctl.dbg_r25["aux_guard"] = 3
    return target_st


def compute_wp_active_steer(ctl, img, v, dt, wp_st):
    """Unified WP-active steering arbitration & Tesla FSD v15 shaping.

    Returns (steer, cand_wp_yel, cand_wp_prelc).
    """
    o = C.OPTS
    fsd = bool(o.get("fsd_smooth"))
    cand_wp_yel = None
    cand_wp_prelc = None

    wp_nav_ref = getattr(ctl, "wp_nav", None)
    if wp_nav_ref is not None:
        tr_now = int(getattr(wp_nav_ref, "transitions", 0))
        leg_now = int(getattr(wp_nav_ref, "leg", 0))
        if tr_now != getattr(ctl, "_wp_prev_tr", tr_now) or leg_now != getattr(ctl, "_wp_prev_leg", leg_now):
            ctl._wp_yel_wide_odo = -1e9
        ctl._wp_prev_tr, ctl._wp_prev_leg = tr_now, leg_now

    in_jx = bool(ctl.dbg_r25.get("nh_on"))
    if in_jx:
        ctl._wp_jx_off_odo = None
        if getattr(ctl, "_wp_jx_odo0", None) is None:
            ctl._wp_jx_odo0 = ctl.odo
    else:
        if getattr(ctl, "_wp_jx_odo0", None) is not None:
            if getattr(ctl, "_wp_jx_off_odo", None) is None:
                ctl._wp_jx_off_odo = ctl.odo
            elif (ctl.odo - ctl._wp_jx_off_odo) >= 4.0:
                ctl._wp_jx_odo0 = None
                ctl._wp_jx_off_odo = None

    wp_in_turn = bool(getattr(wp_nav_ref, "_in_jx", False))
    td_now = float(getattr(wp_nav_ref, "_turn_deg", 0.0)) if wp_nav_ref is not None else 0.0
    wp_cmd_now = ctl.dbg_r25.get("wp_cmd") or "S"
    prev_cmd = getattr(ctl, "_wp_prev_cmd", None)
    if prev_cmd == "R" and wp_cmd_now != "R":
        ctl._wp_r_exit_odo = ctl.odo
        ctl._wp_r_exit_td = float(getattr(ctl, "_wp_prev_td", -90.0))
    ctl._wp_prev_cmd = wp_cmd_now
    ctl._wp_prev_td = td_now

    wp_last_act = getattr(ctl, "_wp_last", None) or {}
    d8_aux_now = wp_last_act.get("d8_aux")
    d10_aux_now = wp_last_act.get("d10_aux")
    dr_vals = [x for x in (d8_aux_now, d10_aux_now) if x is not None]
    d_right_near = min(dr_vals) if dr_vals else None

    # 1. Yellow centerline perception (prefers weather-invariant aux_seg ch 2/1 over HLS)
    yl = None
    straight_yel = False
    if o.get("wp_yellow_guard") or o.get("wp_preturn_lc"):
        aux_seg_yel = wp_last_act.get("aux_seg")
        if aux_seg_yel is not None and getattr(aux_seg_yel, "ndim", 0) == 3 and aux_seg_yel.shape[0] >= 2:
            from ..perception.wphead import aux_seg_yellow_mask

            yel_mask = aux_seg_yellow_mask(
                aux_seg_yel,
                img_hw=img.shape[:2],
                crop_top=float(wp_last_act.get("crop_top", 0.45)),
                thr=float(C.OPTS.get("aux_seg_yellow_thr", 0.45)),
                img_bgr=img,
            )
            yl = centerline.yellow_line_from_mask(yel_mask)
            ctl.dbg_r25["wp_yel_src"] = "aux3" if aux_seg_yel.shape[0] >= 3 else "aux2"
        else:
            yl = centerline.yellow_line(img)
            ctl.dbg_r25["wp_yel_src"] = "hls"
        ctl.dbg_r25["wp_y8"] = None if yl is None else round(yl["y8"], 2)
        conc = 0.0 if yl is None else (yl["n"] / max(yl.get("total", yl["n"]), 1))
        straight_yel = (
            yl is not None
            and abs(yl["slope"]) < 0.22
            and (conc >= 0.55 or (conc >= 0.30 and yl["n"] >= 300 and yl["y8"] > 0.0))
        )
        if o.get("wp_yellow_guard") and (not in_jx) and (not wp_in_turn) and straight_yel and yl["y8"] > -2.5:
            ctl._wp_yel_odo = ctl.odo
            if yl["y8"] < 2.35:
                ctl._wp_yel_near_odo = ctl.odo
            # Genuine multi-lane boulevard only (y8 > 3.4m and not curb-docked on a 2-lane stop!)
            if yl["y8"] > 3.4 and (d10_aux_now is None or d10_aux_now >= 2.2):
                ctl._wp_yel_wide_odo = ctl.odo

    yel_odo = getattr(ctl, "_wp_yel_odo", -1e9)
    jx_odo0 = getattr(ctl, "_wp_jx_odo0", None)
    yel_recent = jx_odo0 is not None and (jx_odo0 - yel_odo) < 15.0
    yel_wide = jx_odo0 is not None and (jx_odo0 - getattr(ctl, "_wp_yel_wide_odo", -1e9)) < 70.0
    entry_m = 14.5 if (yel_wide and (d10_aux_now is None or d10_aux_now >= 4.8)) else 10.0

    wp_lat_raw = wp_last_act.get("lat")
    lh_raw_e = None if wp_lat_raw is None else float(wp_lat_raw.get("e", 0.0))

    # 2. Curb-escape exemption & unified straight-entry inequality bounds for L & R turns
    yel_close_left = yl is not None and -2.5 < yl["y8"] < 1.90
    right_curb_escape = (not yel_close_left) and (
        (d_right_near is not None and d_right_near < 1.55)
        or (d_right_near is None and lh_raw_e is not None and lh_raw_e < -0.35)
    )

    hold_jx_l = (
        in_jx
        and wp_cmd_now == "L"
        and yel_recent
        and (not right_curb_escape)
        and (ctl.odo - jx_odo0) < entry_m
        and (ctl.odo - yel_odo) < (entry_m + 3.0)
    )
    committed_left = wp_cmd_now == "L" and wp_st > 0.16 and ctl.steer_prev > 0.10 and (ctl.odo - yel_odo) > 3.0
    yel_near_now = (straight_yel and yl is not None and -2.5 < yl["y8"] < 2.35) or (
        (not straight_yel) and (ctl.odo - getattr(ctl, "_wp_yel_near_odo", -1e9)) < 18.0
    )
    hold_yel_l = (
        (not in_jx)
        and (not wp_in_turn)
        and (not committed_left)
        and (not right_curb_escape)
        and wp_cmd_now == "L"
        and yel_near_now
    )
    hold_left_straight = hold_jx_l or hold_yel_l
    if hold_yel_l:
        wp_st = min(wp_st, 0.0)
    elif hold_jx_l:
        wp_st = min(wp_st, 0.03)

    # 3. Korean traffic-law straight stop-line & clean launch pull-out for BOTH Left and Right turns
    tl_st_cur = getattr(ctl, "tl", None) or {}
    tl_prestop = (
        tl_st_cur.get("col") in ("red", "yellow")
        and (not tl_st_cur.get("go"))
        and tl_st_cur.get("d") is not None
        and float(tl_st_cur["d"]) > 0.5
    )
    red_l_launch_d = ctl.odo - float(getattr(ctl, "_tl_red_l_launch_odo", -1e9))
    red_l_pullout = 0.0 <= red_l_launch_d < 4.5
    if fsd and (not right_curb_escape) and wp_cmd_now == "L" and (tl_prestop or red_l_pullout) and wp_st > 0.08:
        wp_st = 0.08

    # Post-right-turn R -> L exit settle (e.g. tl_id=17 R -> tl_id=18 L at s=697..705m):
    # Right after popping out of a right turn into an immediately queued Left command, disallow premature
    # leftward steer for 8.0m (unless escaping a tight right curb); if R exited early (-82 < td < -55 deg)
    # on a wide road (d_right_near >= 2.5), apply a gentle -0.065 rad completion taper for 5.5m to finish alignment.
    r_exit_d = ctl.odo - float(getattr(ctl, "_wp_r_exit_odo", -1e9))
    r_exit_td = float(getattr(ctl, "_wp_r_exit_td", -90.0))
    r_to_l_settle = (
        fsd
        and wp_cmd_now == "L"
        and (not right_curb_escape)
        and (0.0 <= r_exit_d < 8.0)
    )
    if r_to_l_settle:
        if r_exit_d < 5.5 and -82.0 < r_exit_td < -55.0 and (d_right_near is None or d_right_near >= 2.5):
            if wp_st > -0.065:
                wp_st = -0.065
        elif wp_st > 0.0:
            wp_st = 0.0

    # Symmetric Right-turn stop-line straightness (eliminates -0.429 pre-crank at tl_id=17 s=666 & tl_id=10 s=1729!)
    # Strictly gated to pre-turn stop-line approach (d<=10m, v<3.0, not mid-turn) so a downstream red light
    # 30m ahead (e.g. tl_id=19 seen mid-turn at s=1544) NEVER clamps an active 90-deg right turn!
    tl_d_cur = float(tl_st_cur["d"]) if tl_st_cur.get("d") is not None else 99.0
    r_pre_turn_pose = (not wp_in_turn) or (abs(td_now) < 10.0)
    r_prestop = tl_prestop and r_pre_turn_pose and tl_d_cur <= 10.0 and v < 3.0
    red_r_launch_d = ctl.odo - float(getattr(ctl, "_tl_red_r_launch_odo", -1e9))
    red_r_pullout = (0.0 <= red_r_launch_d < 2.0) and ((not wp_in_turn) or (abs(td_now) < 12.0))
    if fsd and wp_cmd_now == "R":
        if r_prestop and wp_st < -0.08:
            wp_st = -0.08
        elif red_r_pullout and wp_st < -0.15:
            wp_st = -0.15

    # 4. Right-turn junction anti-branch-flip & exit discipline
    # Never let a premature leftward branch-flip (e.g. s=696 yaw=-168 deg aiming at s=722 left turn) yank the bus
    # back into the oncoming lane: cap <= 0.0 while turn < 84 deg done, and <= 0.03 until R->S completes!
    if (
        fsd
        and wp_cmd_now == "R"
        and (in_jx or wp_in_turn)
        and d_right_near is not None
        and d_right_near >= 2.5
    ):
        r_left_cap = 0.0 if (wp_in_turn and td_now > -84.0) else 0.03
        if wp_st > r_left_cap:
            wp_st = r_left_cap

    if wp_nav_ref is not None and wp_in_turn:
        if wp_cmd_now == "R":
            if v >= 2.5 and wp_st <= -0.38 and td_now <= -10.0:
                ctl._wp_rturn_tight = True
            # Release tight floor at -56 deg (proven 7/7 v16_final stability) so wide exits don't over-cut inside!
            tight_end = -56.0 if fsd else -64.0
            if getattr(ctl, "_wp_rturn_tight", False) and tight_end < td_now <= -12.0:
                r_floor = -0.34 if fsd else -0.38
                r_ok = True
                if fsd and wp_last_act.get("driv_mask") is not None:
                    from ..perception import freespace as FS

                    kr = math.tan(r_floor) / C.WHEELBASE
                    dr_r = FS.d_right(wp_last_act["driv_mask"], kr, X=7.0)
                    r_ok = (FS.corridor(wp_last_act["driv_mask"], kr) >= 0.72) and (dr_r is None or dr_r >= 1.35)
                if r_ok:
                    wp_st = min(wp_st, r_floor)
            # Start gentle mid-turn floor at -24 deg (was -14 deg) so pre-turn lane shift at s=670..678 isn't forced right!
            elif -71.0 < td_now <= (-24.0 if fsd else -14.0):
                wp_st = min(wp_st, -0.14)
            # Post-90-deg weak tail-drift unwind: after turning >=85 deg, damp mild [-0.14, -0.03) drift so
            # WPCommandQueue finishes R->S cleanly at 90 deg instead of overshooting to -95..-99 deg into right lane
            # (untouched on continuing 118-deg curves like s=1405 where wp_st <= -0.25!).
            if fsd and td_now <= -85.0 and -0.14 <= wp_st < -0.03:
                wp_st = wp_st * 0.35
        else:
            ctl._wp_rturn_tight = False
            if wp_cmd_now == "L" and 35.0 <= td_now < 71.0:
                wp_st = max(wp_st, 0.055)
    else:
        ctl._wp_rturn_tight = False

    # 5. Progressive wide-boulevard left-turn envelope:
    #    Keep clean 0.30 entry (<24 deg) to prevent inside median cut (s=1296..1322 and rain-night s=1150..1174),
    #    then open smoothly to 0.37 at turn apex (>=24 deg) so tight boulevard left turns (s=596..620) never starve
    #    & exit wide. Trigger on EITHER yellow-centerline wide boulevard detection OR pure-vision aux_seg wide
    #    intersection width (d10_aux >= 6.5m, latched per turn so exit-lane narrowing does not cause a step jump,
    #    while tight 2-lane T-junctions with d10 ~ 3.9m remain completely uncapped!).
    d_wide_l = d10_aux_now if d10_aux_now is not None else d_right_near
    if (in_jx or wp_in_turn) and wp_cmd_now == "L":
        # Latch wide-intersection flag ONLY at junction entry (|td_now| < 10 deg) so genuine 4-lane boulevards
        # (L_s595/L_s1150/L_s1300, d10=7.95m at entry) engage the 0.30->0.37 envelope, while tight 2-lane
        # T-junctions (L_s275, d10=3.95..5.65m at entry, opening only mid-turn) stay 100% uncapped!
        if (not wp_in_turn or abs(td_now) < 10.0) and d_wide_l is not None and d_wide_l >= 6.5:
            ctl._wp_wide_jx_l = True
    else:
        ctl._wp_wide_jx_l = False
    yel_wide_turn = (ctl.odo - getattr(ctl, "_wp_yel_wide_odo", -1e9)) < 100.0
    wide_jx_left = yel_wide_turn or (fsd and getattr(ctl, "_wp_wide_jx_l", False))
    if wp_cmd_now == "L" and (in_jx or wp_in_turn) and wide_jx_left and not hold_left_straight:
        if fsd:
            l_cap = 0.30 + 0.07 * float(np.clip((td_now - 24.0) / 16.0, 0.0, 1.0))
        else:
            l_cap = 0.29
        wp_st = min(wp_st, l_cap)

    # 6. Lateral pose assist (filtered, uncertainty-weighted, glare-rejected, two-tier progressive straight centering)
    #    Also active on post-turn straight roads (wp_cmd=='S', not wp_in_turn, d10 < 6.5m) even if lane_det hasn't
    #    re-locked (nh_on==1), eliminating slow 50m post-turn recovery at s=227..238 (stop3) & s=1564..1574 (tl19)!
    assist = 0.0
    lh_sd_now = None if wp_lat_raw is None else float(wp_lat_raw.get("sd_e", 0.05))
    assist_road_ok = (not wp_in_turn) and (
        (not in_jx) or (fsd and wp_cmd_now == "S" and d10_aux_now is not None and d10_aux_now < 6.5)
    )
    if not assist_road_ok:
        ctl._lh_filt_e = None
        ctl._lh_filt_psi = None
    lh_filt = None
    lh_w_sd = 0.0
    lh_glare_rej = False
    if wp_lat_raw is not None and assist_road_ok:
        lh_filt, lh_w_sd, lh_glare_rej = ctl._filter_lat_head(
            wp_lat_raw, v, dt, False, wp_in_turn, d_right_near
        )
    if (
        o.get("wp_lat_assist")
        and assist_road_ok
        and abs(wp_st) < 0.08
        and abs(ctl.steer_prev) < 0.08
    ):
        if lh_filt is not None:
            lh = lh_filt
            if fsd:
                if lh_w_sd >= 0.20 and 0.10 < abs(lh["e"]) < 1.65 and abs(lh["psi"]) < 0.22:
                    abs_e = abs(lh["e"])
                    if abs_e <= 0.24:
                        ramp = float(np.clip((abs_e - 0.10) / 0.14, 0.0, 1.0))
                        raw_assist = float(np.clip(lh_w_sd * ramp * (-0.095 * lh["e"] - 0.18 * lh["psi"]), -0.085, 0.085))
                        ema_a = 0.35
                    else:
                        # Progressive firm post-turn / offset recovery: blends 0.095->0.175 over |e|=0.24..0.38m
                        blend = float(np.clip((abs_e - 0.24) / 0.14, 0.0, 1.0))
                        k_e = 0.095 + 0.080 * blend
                        k_psi = 0.18 + 0.06 * blend
                        raw_assist = float(np.clip(lh_w_sd * (-k_e * lh["e"] - k_psi * lh["psi"]), -0.13, 0.13))
                        ema_a = 0.35 + 0.30 * blend
                    if raw_assist < 0.0 and (lh_glare_rej or (d_right_near is not None and d_right_near < 2.05)):
                        raw_assist = 0.0
                    prev_a = float(getattr(ctl, "_assist_ema", 0.0))
                    assist = (1.0 - ema_a) * prev_a + ema_a * raw_assist
                    ctl._assist_ema = assist
                else:
                    ctl._assist_ema = 0.50 * float(getattr(ctl, "_assist_ema", 0.0))
            elif 0.35 < abs(lh["e"]) < 1.50 and abs(lh["psi"]) < 0.20 and lh["sd_e"] < 0.65:
                assist = float(np.clip(-0.09 * lh["e"] - 0.22 * lh["psi"], -0.09, 0.09))
        else:
            lh = ctl._lat_head(img) or getattr(ctl, "_lh_last", None)
            if lh is not None:
                lh_sd_now = float(lh.get("sd_e", 0.05))
                lh_f2, w2, rej2 = ctl._filter_lat_head(lh, v, dt, False, wp_in_turn, d_right_near)
                if lh_f2 is not None and w2 >= 0.20 and 0.25 < abs(lh_f2["e"]) < 1.45 and abs(lh_f2["psi"]) < 0.20:
                    assist = float(np.clip(w2 * (-0.09 * lh_f2["e"] - 0.22 * lh_f2["psi"]), -0.09, 0.09))
                    if assist < 0.0 and (rej2 or (d_right_near is not None and d_right_near < 2.05)):
                        assist = 0.0
    else:
        ctl._lh_last = None
        ctl._assist_ema = 0.0
    if (hold_left_straight or r_to_l_settle) and assist > 0.0:
        assist = 0.0

    # 7. Yellow-centerline guard & optional pre-left-turn lane positioning
    yel_bias = 0.0
    lc_bias = 0.0
    occ_nudge = 0.0
    if o.get("wp_yellow_guard") or o.get("wp_preturn_lc"):
        if o.get("wp_yellow_guard") and (not in_jx) and (not wp_in_turn) and (not committed_left) and straight_yel and yl["y8"] > -2.5:
            if yl["y8"] < 1.85 and wp_st > 0.0:
                wp_st = 0.0
            ctl._wp_yel_n = getattr(ctl, "_wp_yel_n", 0) + 1 if yl["y8"] < 1.65 else 0
            if yl["y8"] < 1.82:
                yel_bias = float(np.clip(-0.18 * (1.82 - yl["y8"]) + 0.35 * min(0.0, yl["slope"]), -0.26, 0.0))
                if ctl._wp_yel_n >= 2 and yl["y8"] < 1.35:
                    yel_bias = min(yel_bias, float(np.clip(-0.15 - 0.07 * (1.35 - yl["y8"]), -0.26, -0.15)))
                    cand_wp_yel = 4.5
                ctl._wp_prelc = False
        else:
            ctl._wp_yel_n = 0
        strict_yel = straight_yel and abs(yl["slope"]) < 0.15
        if (
            o.get("wp_preturn_lc")
            and wp_cmd_now == "L"
            and v > 2.5
            and abs(wp_st) < 0.12
            and abs(ctl.steer_prev) < 0.08
            and ctl._wp_yel_n == 0
            and yl is not None
            and yl["y8"] > 2.35
            and ((not in_jx) or strict_yel)
        ):
            pre_trig = strict_yel and yl["y8"] > 2.9
            ctl._wp_prelc_n = getattr(ctl, "_wp_prelc_n", 0) + 1 if pre_trig else 0
            if ctl._wp_prelc_n >= 2:
                ctl._wp_prelc = True
            if getattr(ctl, "_wp_prelc", False):
                lc_bias = float(np.clip(0.05 * (yl["y8"] - 2.10) + 0.45 * yl["slope"], 0.0, 0.085))
                if lc_bias > 0.0:
                    assist = 0.0
                    cand_wp_prelc = 6.0
        else:
            ctl._wp_prelc_n = 0
            if wp_cmd_now != "L" or v < 1.5 or (yl is not None and yl["y8"] <= 2.35) or (in_jx and not strict_yel):
                ctl._wp_prelc = False
    else:
        ctl._wp_yel_n = 0
        ctl._wp_prelc_n = 0
        if in_jx or v < 1.5 or wp_cmd_now != "L":
            ctl._wp_prelc = False

    # 8. Vision-only lateral clearance around encroaching right-curb parked vehicles (e.g. S3 van)
    occ_yin = getattr(ctl, "occ_yin", None)
    occ_road_ok = (not in_jx) or (d10_aux_now is not None and d10_aux_now < 4.5 and abs(wp_st) < 0.14)
    if (
        ctl.occ_d is not None
        and -1.5 <= ctl.occ_d <= 15.0
        and occ_yin is not None
        and -1.95 < occ_yin < -0.50
        and occ_road_ok
        and not wp_in_turn
        and v > 0.8
        and wp_cmd_now != "R"
        and (yl is None or yl["y8"] > 1.35)
    ):
        gap_need = max(0.0, 2.00 + occ_yin)
        occ_nudge = float(np.clip(0.10 * gap_need, 0.02, 0.075))
        if wp_st < 0.0:
            wp_st = 0.0
        if assist < 0.0:
            assist = 0.0

    ctl.dbg_r25["wp_assist"] = round(assist, 4)
    ctl.dbg_r25["wp_yel_bias"] = round(yel_bias, 4)
    ctl.dbg_r25["wp_prelc"] = round(lc_bias, 4)

    # 9. Unified drivable-corridor projection + Tesla FSD v15 steering-rate shaping
    if fsd:
        if v < 0.20:
            target_st = float(ctl.steer_prev * 0.90) if abs(ctl.steer_prev) > 0.04 else 0.0
        else:
            target_st = float(np.clip(wp_st + assist + yel_bias + lc_bias + occ_nudge, -0.46, 0.40))
            target_st = ctl._aux_corridor_guard(
                target_st, wp_last_act, in_jx, wp_in_turn, v, yl, lh_sd_now, wp_cmd=wp_cmd_now
            )
            if (not in_jx) and (not wp_in_turn) and abs(target_st) < 0.055 and abs(ctl.steer_prev) < 0.055:
                target_st = 0.50 * ctl.steer_prev + 0.50 * target_st
            elif (not in_jx) and (not wp_in_turn) and abs(target_st) < 0.14 and abs(ctl.steer_prev) < 0.14:
                target_st = 0.25 * ctl.steer_prev + 0.75 * target_st
        glare_slew = (
            lh_sd_now is not None
            and lh_sd_now > 0.14
            and (not wp_in_turn)
            and (d10_aux_now is None or d10_aux_now < 4.0)
        )
        if glare_slew:
            slew_lim = 0.50
        elif (not in_jx) and (not wp_in_turn) and abs(target_st) < 0.055:
            slew_lim = 0.72
        elif abs(target_st) < 0.24:
            slew_lim = 0.90
        else:
            slew_lim = 1.05
        steer = slew_step(ctl.steer_prev, target_st, slew_lim, dt)
    else:
        if v < 0.4:
            target_st = 0.0
        else:
            target_st = float(np.clip(wp_st + assist + yel_bias + lc_bias + occ_nudge, -0.46, 0.40))
        steer = slew_step(ctl.steer_prev, target_st, 1.05, dt)

    return steer, cand_wp_yel, cand_wp_prelc


# ---------------------------------------------------------------------------
# Legacy non-WP lateral helpers (preserved 100% for backwards compatibility)
# ---------------------------------------------------------------------------

def yellow_rule(ctl, img, center, jkap, out_center=None):
    """R15/R16 right-hand-traffic invariant for classical junction controller."""
    out_center = center if out_center is None else out_center
    js = ctl.jn.state
    if getattr(ctl, "_jprev", None) == "TURN" and js != "TURN":
        ctl.yel_odo = ctl.odo
    ctl._jprev = js
    ctl.yel_v = None
    if js == "TURN" or not (js == "REACQ" or ctl.odo - getattr(ctl, "yel_odo", -1e9) <= YEL_POST_M):
        ctl.yel_n = 0
        return out_center, None
    yl = centerline.yellow_line(img)
    bad = yl is not None and (
        yl["y8"] < 0.0 if center is None else float(np.polyval(center, 8.0)) > yl["y8"] - C.LANE_W / 2 + YEL_TOL
    )
    ctl.yel_n = getattr(ctl, "yel_n", 0) + 1 if bad else 0
    ctl.dbg_yellow = None if yl is None else round(yl["y8"], 2)
    if ctl.yel_n < YEL_N:
        return out_center, None
    ctl.lane.fits, ctl.lane.hold_conf, ctl.lane.center = [None, None], [0.0, 0.0], None
    if hasattr(ctl, "jpsi"):
        h = ctl.jpsi + math.atan(yl["slope"])
        ctl.jn.psi_tgt = h
        ctl.jn.road_psi, ctl.jn.road_odo, ctl.jn.road_rej = h, ctl.odo, 0
    return np.array([0.0, yl["slope"], yl["y8"] - 8.0 * yl["slope"] - C.LANE_W / 2]), YEL_V


def hold_right(ctl, margin):
    """R17 CARLA_OPTS hold_right_m curvature offset during junction HOLD."""
    f = ctl.lane.fits[1] if getattr(ctl.lane, "fits", None) is not None else None
    if f is None:
        return 0.0
    yr = float(np.polyval(f, junction.C_NEAR))
    if not -BND_YMAX < yr < 0.0:
        return 0.0
    return min(K_BND * max(margin - (-yr - C.BUS_HALF_W), 0.0), BND_MAX)


def freespace_step(ctl, img, steer, v=0.0, dt=C.DT, center=None, conf=0.0):
    """R25-R28 freespace_guard / fs_lane corridor check & recovery."""
    from ..perception import freespace as FS

    o = C.OPTS
    lane_mode = bool(o.get("fs_lane"))
    if not hasattr(ctl, "_fs"):
        ctl._fs = FS.Consec(FS_LANE_N) if lane_mode else FS.Distrust()
        ctl.fs_stop_s, ctl.fs_stuck, ctl.fs_rec_t = 0.0, False, -1e9
        ctl._anchor, ctl._ap = FS.Anchor(), [0.0, 0.0]
    t = getattr(ctl, "t_run", 0.0)
    jst = getattr(getattr(ctl, "jn", None), "state", "LANE")
    states = ("LANE", "REACQ", "HOLD") if o.get("fs_hold") else ("LANE", "REACQ")
    fsrc = o.get("fs_source", "color")
    mc, my = FS.road_mask(img), None
    if fsrc in ("yolop320", "color+yolop320"):
        if not hasattr(ctl, "_yolop"):
            from ..perception.yolop import YOLOP, AsyncMask

            ctl._yolop = AsyncMask(YOLOP())
        my = ctl._yolop.step(img, t)
        if my is not None:
            d10 = FS.d_right(my, 0.0, X=10.0)
            nt = getattr(ctl, "nav_turn", None)
            adj = jst == "LANE" and (nt is None or float(nt["d_m"]) > junction.ENTER_M) and d10 is not None
            ctl.dbg_r25.update(fs_dr10=d10, fs_adj=int(adj and d10 >= FS.ADJ_M))
        ctl.dbg_r25["fs_src"] = 0 if my is None else (1 if fsrc == "yolop320" else 2)
    k = math.tan(steer) / C.WHEELBASE
    ctl.dbg_r25["fs_dr10c"] = FS.d_right(mc, 0.0, X=10.0)
    fc = FS.corridor(mc, k)
    fy = None if my is None else FS.corridor(my, k)
    if fsrc == "yolop320" and my is not None:
        m, frac, notroad, stop_frac = my, fy, fy < FS.FRAC_MIN["yolop"], FS.FRAC_MIN["yolop"]
    else:
        m, frac, stop_frac = mc, fc, FS.FRAC_MIN["color"] + 0.2
        notroad = fc < FS.FRAC_MIN["color"] or (
            fsrc == "color+yolop320" and fy is not None and fc < FS.FRAC_UNC and fy < FS.FRAC_MIN["yolop"]
        )
    on = ctl._fs.step(0.0 if notroad else 1.0, 0.5) if (jst in states and not lane_mode) else False
    if lane_mode:
        on = ctl._fs.step(0.0 if fc < FS_LANE_TH else (1.0 if fc >= FS_LANE_TH + 0.1 else 0.5)) if jst in states else False
    if jst not in states:
        ctl._fs.ema, ctl._fs.on = 0.0, False
        if lane_mode:
            ctl._fs.reset()
    if lane_mode:
        return fs_lane_step(ctl, img, mc, k, steer, v, dt, center, conf, on, jst, states, fc, fy, t)
    rec = bool(o.get("fs_recover"))
    if rec and on:
        ctl.fs_rec_t = t
    active = on or (rec and jst in states and t - ctl.fs_rec_t <= FS_REC_HOLD_S)
    ctl.dbg_r25.update(
        fs_frac=frac, fs_frac_c=fc, fs_frac_y=fy, fs_on=int(on), fs_dr=FS.d_right(m, k), fs_rec=int(rec and active)
    )
    cap = None
    if active:
        kb, fb = FS.best_arc(m, k)
        ctl.dbg_r25.update(fs_kb=kb, fs_fb=fb)
        steer, cap = math.atan(C.WHEELBASE * kb), (FS_REC_V if rec else FS_V)
        if fb < stop_frac:
            cap = 0.0
            if rec and getattr(ctl, "fs_esc", False) and fb >= FS_ESC_FRAC:
                cap = FS_ESC_V
    if rec:
        ctl.fs_stop_s = ctl.fs_stop_s + dt if cap is not None and cap <= FS_ESC_V and v < 0.3 else 0.0
        ctl.fs_stuck = ctl.fs_stop_s > float(o.get("fs_stop_cap", 8.0))
        ctl.fs_esc = active and (ctl.fs_stuck or getattr(ctl, "fs_esc", False))
        ctl.dbg_r25.update(fs_stop_s=round(ctl.fs_stop_s, 2), fs_stuck=int(ctl.fs_stuck), fs_esc=int(ctl.fs_esc))
    return steer, cap


def fs_lane_step(ctl, img, m, k, steer, v, dt, center, conf, on, jst, states, fc, fy, t):
    """R27/R28 fs_lane recovery."""
    from ..perception import freespace as FS

    psi = getattr(ctl, "jpsi", 0.0)
    ctl._ap[0] += v * dt * math.cos(psi)
    ctl._ap[1] += v * dt * math.sin(psi)
    x, y, an = ctl._ap[0], ctl._ap[1], ctl._anchor
    if on:
        ctl.fs_rec_t = t
    active = on or (jst in states and t - ctl.fs_rec_t <= FS_REC_HOLD_S)
    lc = getattr(ctl, "lc", None)
    if jst == "TURN" or (lc is not None and lc.state != "IDLE") or (an.p0 is not None and t - an.t0 > ANCHOR_MAX_S):
        an.p0 = None
    elif (
        not active
        and jst == "LANE"
        and center is not None
        and conf >= ANCHOR_CONF
        and abs(float(np.polyval(center, 0.0))) <= 2.5
    ):
        an.set(x, y, psi, -float(np.polyval(center, 0.0)), math.atan(float(center[1])), ctl.odo)
        an.t0 = t
    e = None
    if an.p0 is not None:
        e, _ = an.offset(x, y, psi)
    ctl.dbg_r25.update(
        fs_frac=fc,
        fs_frac_c=fc,
        fs_frac_y=fy,
        fs_on=int(on),
        fs_rec=int(active),
        fs_anc=None if e is None else round(e, 3),
        fs_anc_age=None if an.p0 is None else round(ctl.odo - an.s0, 1),
    )
    if not active:
        return steer, None
    yl = yellow_left(centerline.yellow_line(img))
    ctl.dbg_r25.update(fs_yel=None if yl is None else round(yl["y8"], 2))
    lr = getattr(ctl, "_lr", None)
    if lr is not None and lr.get("t") == t and lr.get("ec") is not None and lr.get("mask") is not None:
        best = FS.curb_arcs(lr["mask"], m, k, yl, lr["W"])
        if best is not None:
            ctl.dbg_r25.update(fs_kb=best[0], fs_fb=best[1], fs_mode=5)
            return math.atan(C.WHEELBASE * best[0]), FS_LANE_V
    best = FS.lane_arcs(m, k, yl, None)
    if best is not None:
        ctl.dbg_r25.update(fs_kb=best[0], fs_fb=best[1], fs_mode=4)
        return math.atan(C.WHEELBASE * best[0]), FS_REC_V
    kb, fb = FS.best_arc(m, k)
    ctl.dbg_r25.update(fs_kb=kb, fs_fb=fb, fs_mode=6)
    return math.atan(C.WHEELBASE * kb), FS_REC_V


def lat_filter_step(ctl, img, center, conf, v, dt, jst):
    """R29-R36 always-on lateral Kalman filter over [e, psi, W]."""
    from ..perception import freespace as FS
    from ..perception.latfilter import LatFilter, v_cap

    t0 = time.perf_counter()
    r30 = bool(C.OPTS.get("lf_r31"))
    if not hasattr(ctl, "_lf"):
        ctl._lf, ctl._lf_jpsi = LatFilter(r31=r30), None
    t = getattr(ctl, "t_run", 0.0)
    lr = getattr(ctl, "_lr", None)
    if lr is not None and lr.get("t") == t:
        d10, y8 = lr["d10"], (lr.get("y8raw") if r30 else lr["y8"])
    else:
        if not hasattr(ctl, "_yolop"):
            from ..perception.yolop import YOLOP, AsyncMask

            ctl._yolop = AsyncMask(YOLOP())
        yolop_guard = C.OPTS.get("freespace_guard") and C.OPTS.get("fs_source") in ("yolop320", "color+yolop320")
        my = ctl._yolop.step_peek(t) if yolop_guard else ctl._yolop.step(img, t)
        d10 = None if my is None else FS.d_right(my, 0.0, X=10.0)
        yraw = centerline.yellow_line(img)
        yl = yraw if r30 else yellow_left(yraw)
        y8 = None if yl is None else yl["y8"]
        ctl.dbg_r25["fs_dr10"] = d10
    if not C.OPTS.get("freespace_guard") and "fs_dr10c" not in ctl.dbg_r25:
        ctl.dbg_r25["fs_dr10c"] = FS.d_right(FS.road_mask(img), 0.0, X=10.0)
    jp = getattr(ctl, "jpsi", None)
    if jp is None:
        dpsi = v * math.tan(ctl.steer_prev) / C.WHEELBASE * dt
    else:
        dpsi = 0.0 if ctl._lf_jpsi is None else jp - ctl._lf_jpsi
        ctl._lf_jpsi = jp
    lc = getattr(ctl, "lc", None)
    js = "TURN" if (lc is not None and lc.state != "IDLE") else jst
    est = None if center is None else -float(np.polyval(center, 0.0))
    pw = getattr(ctl.lane, "pair_w", None) if hasattr(ctl, "lane") else None
    cnn = ctl._lat_head(img) if C.OPTS.get("lat_head", "off") == "cnn" else None
    ctl._lf.lh_gate = float(C.OPTS.get("lat_head_gate", 0.0) or 0.0)
    e, sd, psi, W, acc = (
        ctl._lf.step(v, dpsi, dt, js, est, conf, d10, y8, pw, cnn=cnn)
        if r30
        else ctl._lf.step(v, dpsi, dt, js, est, conf, d10, y8, cnn=cnn)
    )
    st = cap = None
    ctl.dbg_r25["lf_sb"] = None
    if e is not None and jst in ("LANE", "REACQ") and js != "TURN":
        ctl.dbg_r25["lf_sb"] = None if est is None else round(e - est, 3)
        if center is not None:
            center = np.array(center, float)
            center[-1] = -e
        else:
            center = np.array([0.0, 0.0, -e])
        if sd > (LF30_HOLD_SD if r30 else LF_HOLD_SD):
            st, cap = -LF_K_PSI * psi, LF_HOLD_V
        elif r30 and sd >= 1.0:
            cap = LF30_MID_V
    vc = v_cap(sd, sd_lo=1.0, sd_hi=2.0) if r30 else v_cap(sd)
    if r30 and jst not in ("LANE", "REACQ"):
        vc = None
    cap = vc if cap is None else (cap if vc is None else min(cap, vc))
    if r30:
        lf = ctl._lf
        rn = [None if n is None else round(n, 2) for n in lf.nis]
        ctl.dbg_r25.update(
            lf_nis_e=rn[0],
            lf_nis_d=rn[1],
            lf_nis_y=rn[2],
            lf_assoc=lf.code,
            lf_yoff=lf.yoff,
            lf_pw=None if pw is None else round(pw, 2),
            lf_wchk=None if pw is None else int(2.8 <= pw <= 4.2),
            lf_yside=None if y8 is None else (1 if y8 >= 0 else -1),
        )
    ctl.dbg_r25.update(
        lf_e=None if e is None else round(e, 3),
        lf_sd=None if sd is None else round(sd, 3),
        lf_psi=None if psi is None else round(psi, 4),
        lf_W=None if W is None else round(W, 3),
        lf_acc=acc,
        lf_lhg=getattr(ctl._lf, "lhg", 0),
        lf_hold=int(st is not None),
        lf_ms=round((time.perf_counter() - t0) * 1e3, 3),
    )
    return center, st, cap


def lat_ref_step(ctl, img, center, conf):
    """R28-prep lat_ref='curb' curb lateral reference fallback."""
    from ..perception import freespace as FS
    from ..perception.curbref import CurbRef

    if not hasattr(ctl, "_curb"):
        ctl._curb = CurbRef(n=int(C.OPTS.get("lat_ref_n", 5)))
    if not hasattr(ctl, "_yolop"):
        from ..perception.yolop import YOLOP, AsyncMask

        ctl._yolop = AsyncMask(YOLOP())
    t = getattr(ctl, "t_run", 0.0)
    my = (
        ctl._yolop.step(img, t)
        if C.OPTS.get("fs_source") not in ("yolop320", "color+yolop320") or not C.OPTS.get("freespace_guard")
        else ctl._yolop.step_peek(t)
    )
    d10 = None if my is None else FS.d_right(my, 0.0, X=10.0)
    yraw = centerline.yellow_line(img)
    yl = yellow_left(yraw)
    nt = getattr(ctl, "nav_turn", None)
    jst = getattr(getattr(ctl, "jn", None), "state", "LANE")
    est = None if center is None else -float(np.polyval(center, 0.0))
    ref, on, ec = ctl._curb.step(
        jst, est, conf, d10, None if nt is None else float(nt["d_m"]), None if yl is None else yl["y8"]
    )
    ctl._lr = dict(
        t=t,
        ec=ec,
        est=est,
        mask=my,
        W=ctl._curb.W,
        d10=d10,
        y8=None if yl is None else yl["y8"],
        y8raw=None if yraw is None else yraw["y8"],
    )
    ctl.dbg_r25["fs_dr10"] = d10
    ctl.dbg_r25.update(
        lr_on=int(on),
        lr_ec=ec,
        lr_d10=d10,
        lr_W=round(ctl._curb.W, 3),
        lr_yel=None if yl is None else round(yl["y8"], 2),
    )
    if not on or ref is None:
        return center
    if center is None:
        return np.array([0.0, 0.0, -ref])
    c = np.array(center, dtype=float)
    c[2] = -ref
    return c
