"""Pure-vision Traffic Light FSM, 2026 Korean Road Traffic Act Strict RTOR (incl. HOLD_CROSS_VEH), and Stop-Dock TL Priority.

100% R1 Pure-Vision compliant (zero CARLA/sim/eval/GT imports).
Implements strict 2026 Korean Road Traffic Act (도로교통법 시행규칙 [별표 2]):
  - Straight (S) / Left (L): obey overhead vehicle signal (cls 9 VEH_TL) exclusively; never stop for PED_TL, never RTOR.
  - Yellow dilemma zone: smooth comfort stop when reachable at <= A_TL_Y; clean commit when already past/unstoppable;
    stale yellow commit resets immediately if a new far RED signal enters FOV.
  - Right Turn On Red (R + VEH_TL RED) — MANDATORY FULL STOP (v < 0.25 m/s behind stop line) ALWAYS REQUIRED:
      * HOLD_PED: absolute yield whenever any pedestrian is on or stepping into the crosswalk (resets pause timer).
      * PAUSE_PED_RED -> HOLD_CROSS_VEH -> GO_AFTER_PAUSE: when ped_tl == 'red' and crosswalk clear, mandatory full stop
        >= 1.55 s behind stop line; left cross-traffic scan via LeftCrossTrafficMonitor starts at >= 1.00 s.
      * PAUSE_3S -> HOLD_CROSS_VEH -> GO_AFTER_3S: when ped_tl == 'green' or unknown (None) and crosswalk clear,
        mandatory full stop >= 3.05 s behind stop line; left cross-traffic scan starts at >= 2.50 s.
  - Stop-docking priority: when an imminent bus stop sits before/at a downstream red stop line (e.g. stop8/tl_id=18),
    complete curbside docking & passenger boarding FIRST, then enforce TL/RTOR strictly on departure.
"""
from collections import deque
import math

from .. import config as C
from ..perception import dl_detector
from ..perception import side_vision
from ..perception.distance import ground_to_pixel
from ..perception.stop_marker import detect_stop_line
from ..perception.traffic_light import detect_tl
import numpy as np


TL_N, TL_M, TL_LOST = 5, 3, 20     # 3-of-5 colour persistence; 20 frames (1 s) without a lamp -> no light
A_TL, A_TL_Y = 1.6, 2.5            # stop profile [m/s^2]; yellow: stop only if the line is reachable at <= 2.5 m/s^2
TL_MARGIN = 1.0                    # stop with the bus front 1 m before the line (never on it)
TL_SIG_OFF = 15.0                  # fallback before line/zebra seen: far-side intersection gantry offset (m)
RTOR_PAUSE_S = 3.05                # 2026 Korean Road Traffic Act mandatory full pause when ped_tl green/unknown (>= 3.0 s)
RTOR_CROSS_CHECK_S = 2.50          # Begin left-camera cross-traffic scan right before PAUSE_3S finishes
RTOR_PED_RED_PAUSE_S = 1.55        # 2026 Korean Road Traffic Act mandatory full pause when ped_tl red & clear (>= 1.5 s)
RTOR_PED_RED_CROSS_CHECK_S = 1.00  # Begin left-camera cross-traffic scan right before PAUSE_PED_RED finishes


def init_tl_state(fsd=False):
    """Initialize traffic-light + 2026 Korean RTOR FSM state dict."""
    tl_n = 10 if fsd else TL_N
    return dict(
        hist=deque(maxlen=tl_n),
        ped_hist=deque(maxlen=5),
        lost=0,
        ped_lost=0,
        col=None,
        ped_col=None,
        d=None,
        meas=False,
        go=False,
        box=None,
        ped_box=None,
        rtor_state=None,
        rtor_pause_s=0.0,
        rtor_target_s=0.0,
        stop_dock_prio=False,
        cross_veh_boxes=[],
        cross_veh_count=0,
        cross_veh_min_dist=None,
    )


def _get_rtor_left_monitor(ctl):
    """Lazily create stateful LeftCrossTrafficMonitor on controller."""
    mon = getattr(ctl, "_rtor_left_mon", None)
    max_hold = float(C.OPTS.get("rtor_cross_max_hold_s", 8.0))
    if mon is None or abs(float(getattr(mon, "max_hold_s", max_hold)) - max_hold) > 1e-3:
        mon = side_vision.LeftCrossTrafficMonitor(
            every=2,
            clear_s=0.60,
            max_hold_s=max_hold,
            conf=side_vision.RTOR_LEFT_CONF_DEFAULT,
            size="192x320",
        )
        ctl._rtor_left_mon = mon
    return mon


def _reset_rtor_left_monitor(ctl, st=None):
    mon = getattr(ctl, "_rtor_left_mon", None)
    if mon is not None:
        mon.reset()
    if st is not None:
        st["cross_veh_boxes"] = []
        st["cross_veh_count"] = 0
        st["cross_veh_min_dist"] = None


def needs_rtor_left_cam(ctl):
    """True when the controller is actively in or approaching a 2026 Korean RTOR merge and benefits from left_bgr."""
    st = getattr(ctl, "tl", None)
    if not isinstance(st, dict):
        return False
    wp_cmd = (getattr(ctl, "dbg_r25", None) or {}).get("wp_cmd") or "S"
    if wp_cmd != "R":
        return False
    rstate = st.get("rtor_state")
    if rstate == "HOLD_CROSS_VEH":
        return True
    if rstate == "PAUSE_PED_RED":
        cross_pr = float(C.OPTS.get("rtor_ped_red_cross_check_s", RTOR_PED_RED_CROSS_CHECK_S))
        return float(st.get("rtor_pause_s", 0.0)) >= max(0.0, cross_pr - 0.30)
    if rstate == "PAUSE_3S":
        cross_s = float(C.OPTS.get("rtor_cross_check_s", RTOR_CROSS_CHECK_S))
        return float(st.get("rtor_pause_s", 0.0)) >= max(0.0, cross_s - 0.30)
    return False


def crosswalk_ped_present(peds_confirmed, prev_ped_info=()):
    """Pure-vision check: is any confirmed pedestrian currently on or stepping into the crosswalk ahead?"""
    for t in peds_confirmed:
        if getattr(t, "released", False) or getattr(t, "misses", 0) > 6:
            continue
        z, y, dy = float(t.Z), float(t.Y), float(t.dY)
        if 0.0 <= z <= 20.0:
            if -3.6 <= y <= 3.6:
                return True
            if -4.8 <= y <= 4.5 and (y * dy < -0.25 * abs(y)):
                return True
    for t, hit, _, _ in (prev_ped_info or ()):
        if hit and not getattr(t, "released", False) and 0.0 <= float(t.Z) <= 22.0:
            return True
    return False


def sync_tl_dbg(dbg_r25, st):
    """Mirror TL / 2026 RTOR telemetry fields into controller.dbg_r25."""
    dbg_r25.update(
        tl_ped_col=st.get("ped_col"),
        tl_rtor_state=st.get("rtor_state"),
        tl_rtor_pause_s=round(float(st.get("rtor_pause_s", 0.0)), 2),
        tl_rtor_target_s=round(float(st.get("rtor_target_s", 0.0)), 2),
        tl_stop_dock_prio=int(bool(st.get("stop_dock_prio", False))),
        tl_rtor_cross_n=int(st.get("cross_veh_count", 0) or 0),
        tl_rtor_cross_dist=st.get("cross_veh_min_dist"),
    )


def step_tl_fsm(
    ctl,
    img,
    v,
    dt,
    center,
    y_h,
    *,
    detect_stop_line_fn=detect_stop_line,
    detect_tl_fn=detect_tl,
    left_bgr=None,
):
    """Run one tick of the traffic-light & Korean RTOR state machine.

    Returns (cand_v or None, a_ff or None).
    """
    st = ctl.tl
    fsd = bool(C.OPTS.get("fsd_smooth"))
    if "ped_hist" not in st:
        st["ped_hist"] = deque(maxlen=5)
    st.setdefault("ped_lost", 0)
    st.setdefault("ped_col", None)
    st.setdefault("ped_box", None)
    st.setdefault("rtor_state", None)
    st.setdefault("rtor_pause_s", 0.0)
    st.setdefault("rtor_target_s", 0.0)
    st.setdefault("cross_veh_boxes", [])
    st.setdefault("cross_veh_count", 0)
    st.setdefault("cross_veh_min_dist", None)
    st["stop_dock_prio"] = False

    if left_bgr is None:
        left_bgr = getattr(ctl, "_left_bgr", None)

    if st["d"] is not None:
        st["d"] -= v * dt

    cool_t = max(0.0, st.get("cool_t", 0.0) - dt)
    st["cool_t"] = cool_t
    cool_odo = st.get("cool_odo")
    if cool_odo is not None:
        st["cool_age"] = st.get("cool_age", 0.0) + dt
        if ctl.odo >= cool_odo or st["cool_age"] >= 12.0:
            cool_odo = st["cool_odo"] = None
            st["cool_age"] = 0.0
    if cool_t > 0.0 or cool_odo is not None:
        st["hist"].clear()
        keep_rtor = st.get("rtor_state") if st.get("rtor_state") in ("GO_AFTER_3S", "GO_AFTER_PAUSE") else None
        keep_pause = float(st.get("rtor_pause_s", 0.0)) if keep_rtor else 0.0
        keep_target = float(st.get("rtor_target_s", 0.0)) if keep_rtor else 0.0
        _reset_rtor_left_monitor(ctl, st)
        st.update(
            col=None,
            lost=0,
            d=None,
            meas=False,
            go=False,
            held=0.0,
            noev=0.0,
            box=None,
            rtor_state=keep_rtor,
            rtor_pause_s=keep_pause,
            rtor_target_s=keep_target,
        )
        sync_tl_dbg(ctl.dbg_r25, st)
        return None, None

    # Track class-10 crosswalk pedestrian signal independently (used ONLY for right-turn RTOR, NEVER for S/L!)
    if C.OPTS["det_backend"] == "yolo11n" and C.OPTS.get("ped_tl", True):
        pdet = dl_detector.detect_ped_tl_yolo(img, y_h)
        pcol_raw = pdet["color"] if (pdet is not None and pdet.get("color") in ("red", "green")) else None
        st["ped_box"] = pdet["box"] if pdet is not None else None
        st["ped_hist"].append(pcol_raw)
        st["ped_lost"] = 0 if pcol_raw is not None else st["ped_lost"] + 1
        pcnt = {c: st["ped_hist"].count(c) for c in ("red", "green")}
        pbest = max(pcnt, key=pcnt.get)
        if pcnt[pbest] >= 3:
            st["ped_col"] = pbest
        elif st["ped_lost"] >= 10:
            st["ped_col"] = None
    else:
        st["ped_col"] = None
        st["ped_box"] = None

    # Only widen lateral tracking corridor when ALREADY locked onto an active red/yellow signal
    already_active = st.get("col") in ("red", "yellow")
    det = (
        dl_detector.detect_tl_yolo(img, y_h, already_active=already_active)
        if C.OPTS["det_backend"] == "yolo11n"
        else detect_tl_fn(img, y_h)
    )
    mid_turn = abs(float(getattr(ctl, "steer_prev", 0.0))) > 0.32 and v > 2.0
    if fsd and det is not None and not already_active:
        if mid_turn and det.get("color") in ("red", "yellow"):
            det = None
    if det is not None:
        st["last_y"] = det["box"][1]
    st["box"] = det["box"] if det else None
    st["hist"].append(det["color"] if det else None)
    st["lost"] = 0 if det else st["lost"] + 1
    cnt = {c: st["hist"].count(c) for c in ("red", "yellow", "green")}
    best = max(cnt, key=cnt.get)
    prev = st["col"]
    tl_m = 4 if fsd else TL_M
    adapt_r = float(getattr(ctl, "_adapt_risk", 0.0)) if fsd else 0.0
    if (
        fsd
        and det is not None
        and best in ("red", "yellow")
        and (
            (float(det.get("score") or 0.0) >= 0.70 and float(det.get("p_cls") or 0.0) >= 0.92)
            or (adapt_r >= 0.35 and float(det.get("score") or 0.0) >= 0.55 and float(det.get("p_cls") or 0.0) >= 0.94)
        )
    ):
        tl_m = 3

    wp_cmd = ctl.dbg_r25.get("wp_cmd") or "S"
    rtor_holding = st.get("rtor_state") in ("PAUSE_3S", "PAUSE_PED_RED", "HOLD_CROSS_VEH", "HOLD_PED")
    max_cross_hold = float(C.OPTS.get("rtor_cross_max_hold_s", 8.0))
    rtor_protect_s = RTOR_PAUSE_S + (max_cross_hold + 1.0 if st.get("rtor_state") in ("HOLD_CROSS_VEH", "HOLD_PED") else 0.5)

    tl_lost = 16 if fsd else TL_LOST
    if fsd and prev == "red" and v < 0.35:
        # Never drop a standstill red-light lock on brief 0.8s rain/night occlusion (kills tl <-> wp_jx_turn chatter)
        tl_lost = max(tl_lost, 40)
    if fsd and C.OPTS.get("rtor_kr", True) and prev == "red" and wp_cmd == "R" and rtor_holding and v < 0.35:
        # Never drop an active Korean RTOR pause / left cross-traffic yield if near-side gantry leaves top FOV
        tl_lost = max(tl_lost, int(math.ceil(rtor_protect_s / max(float(dt), 0.01))))

    hi_green = (
        det is not None
        and det["color"] == "green"
        and float(det.get("score") or 0.0) >= 0.65
        and float(det.get("p_cls") or 0.0) >= 0.90
    )
    if fsd and prev in ("red", "yellow"):
        # Clean hi_green keeps 1-tick moving / 2-tick standstill release; weak rain-night green at standstill needs 3 ticks
        green_need = 1 if (hi_green and v > 0.8) else (2 if (hi_green or v >= 0.35) else 3)
    else:
        green_need = tl_m
    green_release = (
        fsd
        and prev in ("red", "yellow")
        and cnt["green"] >= green_need
        and det is not None
        and det["color"] == "green"
    )
    if green_release or (best == "green" and cnt["green"] >= green_need):
        if fsd and prev in ("red", "yellow"):
            prev_held = float(st.get("held", 0.0))
            was_held = prev_held >= 0.4
            if was_held and wp_cmd == "L":
                ctl._tl_red_l_launch_odo = ctl.odo
            elif was_held and wp_cmd == "R":
                ctl._tl_red_r_launch_odo = ctl.odo
            st["hist"].clear()
            _reset_rtor_left_monitor(ctl, st)
            st.update(
                col="green",
                lost=0,
                d=None,
                meas=False,
                go=False,
                held=0.0,
                noev=0.0,
                rtor_state=None,
                rtor_pause_s=0.0,
            )
            if was_held:
                st.update(cool_t=5.0, cool_odo=ctl.odo + 20.0, cool_age=0.0)
            elif v < 0.35 and prev_held >= 0.10:
                st.update(cool_t=2.5, cool_odo=ctl.odo + 12.0, cool_age=0.0)
            sync_tl_dbg(ctl.dbg_r25, st)
            return None, None
        st["col"] = "green"
    elif cnt[best] >= tl_m:
        st["col"] = best
    elif st["lost"] >= tl_lost:
        st["col"] = None

    col = st["col"]
    if fsd and col in ("red", "yellow") and v < 0.35:
        if wp_cmd == "L":
            ctl._tl_red_l_launch_odo = ctl.odo
        elif wp_cmd == "R":
            ctl._tl_red_r_launch_odo = ctl.odo

    if C.OPTS.get("tl_noev_s") or C.OPTS.get("tl_hold_max_s"):   # R15 (CARLA_OPTS): stop-hold timeouts
        ev = det is not None and det["color"] in ("red", "yellow")
        st["noev"] = 0.0 if ev else st.get("noev", 0.0) + dt
        st["held"] = st.get("held", 0.0) + dt if (col in ("red", "yellow") and v < 0.3) else 0.0
        eff_noev = float(C.OPTS["tl_noev_s"]) if C.OPTS.get("tl_noev_s") else None
        if (
            eff_noev is not None
            and fsd
            and C.OPTS.get("rtor_kr", True)
            and col == "red"
            and wp_cmd == "R"
            and st.get("rtor_state") in ("PAUSE_3S", "PAUSE_PED_RED", "HOLD_CROSS_VEH", "HOLD_PED")
        ):
            eff_noev = max(eff_noev, rtor_protect_s)
        noev_hit = bool(eff_noev and st["noev"] >= eff_noev)
        hold_hit = bool(C.OPTS.get("tl_hold_max_s") and st["held"] >= C.OPTS["tl_hold_max_s"])
        if col in ("red", "yellow") and (noev_hit or hold_hit):
            was_held = st.get("held", 0.0) >= 0.4
            st["hist"].clear()
            _reset_rtor_left_monitor(ctl, st)
            st.update(
                col=None,
                lost=0,
                held=0.0,
                noev=0.0,
                released=st.get("released", 0) + 1,
                rtor_state=None,
                rtor_pause_s=0.0,
            )
            if hold_hit or (fsd and noev_hit and was_held):
                st["cool_t"] = 5.0
                st["cool_odo"] = ctl.odo + 20.0
                st["cool_age"] = 0.0
            col = None

    if col not in ("red", "yellow"):
        _reset_rtor_left_monitor(ctl, st)
        st.update(d=None, meas=False, go=False, go_age=0.0, rtor_state=None, rtor_pause_s=0.0)
        sync_tl_dbg(ctl.dbg_r25, st)
        return None, None

    lc = (lambda Z: ground_to_pixel(Z, np.polyval(center, Z))[0]) if center is not None else None
    line = detect_stop_line_fn(img, lc, y_h)
    Zs = det["Z"] if det else None
    if fsd:
        if Zs is not None:
            line_max = min(22.0, Zs - (12.0 if Zs > 30.0 else 3.0))
        else:
            line_max = 22.0
        line_ok = line is not None and 5.0 <= line[1] <= line_max
    else:
        line_ok = line is not None and line[1] > 5.5 and (Zs is None or line[1] < Zs - 3.0)

    if st["go"]:                       # committed through yellow: keep going until the light is green / gone
        st["go_age"] = st.get("go_age", 0.0) + dt
        new_red = (
            fsd
            and col == "red"
            and (
                (line_ok and line[1] >= 6.0)
                or (Zs is not None and Zs >= 38.0)
                or (st["go_age"] >= 4.0 and (Zs is None or Zs >= 22.0))
            )
        )
        if new_red:
            st.update(go=False, go_age=0.0, d=None, meas=False)
        else:
            sync_tl_dbg(ctl.dbg_r25, st)
            return None, None

    if line_ok:
        if not st["meas"] or st["d"] is None:
            st["d"], st["meas"] = line[1], True
        elif abs(line[1] - st["d"]) < 3.0:
            st["d"] = 0.5 * st["d"] + 0.5 * line[1]
        elif fsd and line[1] < st["d"] - 3.0 and st["d"] > 14.0:
            st["d"] = line[1]
    elif fsd and ctl.cw_d is not None and 2.5 <= ctl.cw_d <= 22.0 and (Zs is None or ctl.cw_d < Zs - (10.0 if Zs > 30.0 else 2.0)):
        cw_s = max(ctl.cw_d - 2.5, 0.0)
        if not st["meas"] or st["d"] is None:
            st["d"], st["meas"] = cw_s, True
        elif abs(cw_s - st["d"]) < 3.5:
            st["d"] = 0.5 * st["d"] + 0.5 * cw_s
        elif cw_s < st["d"] - 3.5 and st["d"] > 14.0:
            st["d"] = cw_s
    elif not st["meas"] and Zs is not None:
        sig_off = 28.0 if fsd else TL_SIG_OFF
        z0 = max(Zs - sig_off, 0.0)
        st["d"] = z0 if st["d"] is None else 0.5 * st["d"] + 0.5 * z0

    # Bus-stop docking priority (e.g. stop8 at s=1525.7m right at tl_id=18)
    d_dock = getattr(ctl, "_stop_dock_d", None)
    if d_dock is None and (ctl.odo - float(getattr(ctl, "_stop_dwell_odo", -1e9))) >= 10.0:
        _dbg = getattr(ctl, "dbg", None) or {}
        _cands = []
        for _k, _lim in (("stop_right_det", 12.0), ("stop_front_det", 15.0)):
            _val = _dbg.get(_k)
            if isinstance(_val, dict) and _val.get("dist_m") is not None and 0.0 <= float(_val["dist_m"]) <= _lim:
                _cands.append(float(_val["dist_m"]))
        if ctl.state == "APPROACH" and ctl.stop_d is not None and 0.0 <= float(ctl.stop_d) <= 15.0:
            _cands.append(float(ctl.stop_d))
        if _cands:
            d_dock = min(_cands)
    if (
        fsd
        and C.OPTS.get("stop_dock_tl_prio", True)
        and d_dock is not None
        and d_dock <= 15.0
        and (st["d"] is None or d_dock <= float(st["d"]) + 3.5)
    ):
        st["stop_dock_prio"] = True
        st["held"] = 0.0
        st["rtor_state"] = None
        st["rtor_pause_s"] = 0.0
        _reset_rtor_left_monitor(ctl, st)
        sync_tl_dbg(ctl.dbg_r25, st)
        return None, None

    if st["d"] is None:
        sync_tl_dbg(ctl.dbg_r25, st)
        return None, None

    # Yellow dilemma-zone decision (smooth stop vs commit)
    if col == "yellow" and prev != "yellow" and not st["go"]:
        if fsd:
            d_eff_y = st["d"] - TL_MARGIN
            a_y = 1.6 if not st["meas"] else A_TL_Y
            past_unmeas = prev == "green" and (not st["meas"]) and v > 2.5 and Zs is not None and Zs <= 37.5
            st["go"] = past_unmeas or (d_eff_y < v * v / (2.0 * a_y))
            if st["go"]:
                st["go_age"] = 0.0
        else:
            st["go"] = st["d"] < v * v / (2 * A_TL_Y)
    if st["go"]:
        sync_tl_dbg(ctl.dbg_r25, st)
        return None, None

    d = st["d"] - TL_MARGIN
    st_abs = abs(float(getattr(ctl, "steer_prev", 0.0)))
    fresh_impossible = fsd and (prev not in ("red", "yellow")) and (
        (st["d"] <= 1.2 and v > 2.4) or (st_abs >= 0.14 and st["d"] < 3.0 and v > 2.0)
    )
    past_line_moving = fsd and ((st["d"] <= 0.10 and v > 2.4) or (st["meas"] and d < -4.5 and v > 2.0))
    if fresh_impossible or past_line_moving:
        st["hist"].clear()
        _reset_rtor_left_monitor(ctl, st)
        st.update(col=None, d=None, meas=False, go=False, rtor_state=None, rtor_pause_s=0.0)
        sync_tl_dbg(ctl.dbg_r25, st)
        return None, None

    # 2026 Korean Road Traffic Act [Schedule 2] Strict Right-Turn-On-Red (cmd == 'R' when vehicle_tl == 'red'):
    # Mandatory full stop (v < 0.25 m/s behind stop line) ALWAYS required — no-stop GO_PED_RED is forbidden!
    #   - ped_present      -> HOLD_PED (resets pause timer, absolute yield)
    #   - ped_col == 'red' -> PAUSE_PED_RED (>= 1.55s full stop, left cross-traffic scan >= 1.00s) -> GO_AFTER_PAUSE
    #   - ped_col green/None -> PAUSE_3S (>= 3.05s full stop, left cross-traffic scan >= 2.50s) -> GO_AFTER_3S
    cross_check_on = bool(C.OPTS.get("rtor_cross_check", True))
    if fsd and C.OPTS.get("rtor_kr", True) and col == "red" and wp_cmd == "R":
        ped_col = st.get("ped_col")
        ped_present = ctl._crosswalk_ped_present()
        if ped_present:
            st["rtor_state"] = "HOLD_PED"
            st["rtor_pause_s"] = 0.0
            st["rtor_target_s"] = RTOR_PAUSE_S
            _reset_rtor_left_monitor(ctl, st)
        else:
            ped_red_mode = (ped_col == "red")
            pause_req = float(C.OPTS.get("rtor_ped_red_pause_s", RTOR_PED_RED_PAUSE_S)) if ped_red_mode else RTOR_PAUSE_S
            cross_start = (
                float(C.OPTS.get("rtor_ped_red_cross_check_s", RTOR_PED_RED_CROSS_CHECK_S))
                if ped_red_mode
                else float(C.OPTS.get("rtor_cross_check_s", RTOR_CROSS_CHECK_S))
            )
            pause_label = "PAUSE_PED_RED" if ped_red_mode else "PAUSE_3S"
            go_label = "GO_AFTER_PAUSE" if ped_red_mode else "GO_AFTER_3S"
            st["rtor_target_s"] = pause_req

            if v < 0.25 and d <= 7.0:
                pause_next = float(st.get("rtor_pause_s", 0.0)) + dt
                # Scan left cross-traffic right before pause finishes (>= 1.00s for PAUSE_PED_RED, >= 2.50s for PAUSE_3S)
                cross_hold = False
                if cross_check_on and left_bgr is not None and (
                    pause_next >= cross_start - 1e-6 or st.get("rtor_state") == "HOLD_CROSS_VEH"
                ):
                    mon = _get_rtor_left_monitor(ctl)
                    cross_hold, cinfo = mon.step(left_bgr, dt)
                    st["cross_veh_boxes"] = cinfo["boxes"]
                    st["cross_veh_count"] = cinfo["count"]
                    st["cross_veh_min_dist"] = cinfo["min_dist_m"]
                else:
                    st["cross_veh_boxes"] = []
                    st["cross_veh_count"] = 0
                    st["cross_veh_min_dist"] = None

                st["rtor_pause_s"] = min(pause_next, pause_req) if cross_hold else pause_next
                if cross_hold:
                    st["rtor_state"] = "HOLD_CROSS_VEH"
                elif st["rtor_pause_s"] >= pause_req - 1e-6:
                    pause_done = float(st["rtor_pause_s"])
                    ctl._tl_red_r_launch_odo = ctl.odo
                    st["hist"].clear()
                    _reset_rtor_left_monitor(ctl, st)
                    st.update(
                        col=None,
                        lost=0,
                        d=None,
                        meas=False,
                        go=False,
                        held=0.0,
                        noev=0.0,
                        cool_t=3.5,
                        cool_odo=ctl.odo + 18.0,
                        cool_age=0.0,
                        rtor_state=go_label,
                        rtor_pause_s=pause_done,
                        rtor_target_s=pause_req,
                    )
                    sync_tl_dbg(ctl.dbg_r25, st)
                    return None, None
                else:
                    st["rtor_state"] = pause_label
            elif d > 7.5:
                st["rtor_pause_s"] = 0.0
                st["rtor_state"] = pause_label
                _reset_rtor_left_monitor(ctl, st)
            else:
                st["rtor_state"] = pause_label
    else:
        st["rtor_state"] = None
        st["rtor_pause_s"] = 0.0
        st["rtor_target_s"] = 0.0
        _reset_rtor_left_monitor(ctl, st)

    sync_tl_dbg(ctl.dbg_r25, st)
    if fsd and col == "red" and v < 0.35 and d <= 6.5:
        return 0.0, -1.50
    adapt_risk = float(getattr(ctl, "_adapt_risk", 0.0)) if fsd else 0.0
    # Smooth S-curve comfort stopping profile into stop lines (weather/night adaptive; natural coast-to-rest near line)
    if fsd and v < 2.1 and d < 6.0:
        a_tl = 0.72
    else:
        a_tl = (1.40 - 0.15 * adapt_risk) if fsd else A_TL
    a_ff = -v * v / (2.0 * max(d, 0.05)) if d <= v * v / (2.0 * a_tl) + 0.5 else None
    if fsd and col in ("red", "yellow") and d <= 0.45 and v > 0.55:
        a_ff = min(a_ff if a_ff is not None else -1.55, -1.55)
    if fsd and a_ff is not None and d > 4.0:
        a_ff = max(a_ff, -2.4)
    if C.OPTS.get("tl_ff_min_v") and v < C.OPTS["tl_ff_min_v"] and d > 0.0:
        a_ff = None
    return math.sqrt(2.0 * a_tl * max(d, 0.0)), a_ff
