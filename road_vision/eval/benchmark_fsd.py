"""FSD-Grade Quantitative Benchmark Suite for ROAD Autonomous Bus (route9 + 9 scenarios).

Runs strict GT route9 closed-loop evaluation and scores ride comfort, smoothness, zero-stutter stability,
cornering velocity retention, boarding integrity (zero premature pax movement), duplicate-shelter removal,
lateral accuracy, scenario timing/PASS, and control FPS into an objective 0-100 FSD Score.
"""
import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from eval.benchmark_road import cleanup_carla_world, run_once


def analyze_frames_csv(csv_path, stop_route_s=None, scen_info=None):
    """Extract deep FSD ride-comfort, stutter, cornering, and pre-stop braking metrics from frames.csv."""
    if not csv_path or not os.path.isfile(csv_path):
        return {}
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if len(rows) < 20:
        return {}
    dt = 0.05
    t = np.array([float(r["t"]) for r in rows], float)
    s = np.array([float(r.get("route_s") or 0.0) for r in rows], float)
    v = np.array([float(r["v"]) for r in rows], float)
    st = np.array([float(r["steer_rad"]) for r in rows], float)
    brk = np.array([float(r["brake"]) for r in rows], float)
    thr = np.array([float(r["throttle"]) for r in rows], float)
    bsrc = [r.get("brake_reason") or "" for r in rows]
    vsrc = [r.get("v_src") or "" for r in rows]

    # Longitudinal accel & smoothed jerk (slice [2:-2] to avoid convolve edge artifacts)
    v_sm = np.convolve(v, np.ones(3) / 3.0, mode="valid")
    a = np.diff(v_sm) / dt
    j = np.diff(a) / dt

    # 1. Throttle <-> Brake rapid chatter switches (< 2.0 s)
    chatter = 0
    state = 0
    last_sw = -99.0
    for i in range(len(rows)):
        ns = -1 if brk[i] > 0.05 else (1 if thr[i] > 0.10 else 0)
        if ns != 0 and state != 0 and ns != state:
            if t[i] - last_sw < 2.0:
                chatter += 1
            last_sw = t[i]
        if ns != 0:
            state = ns

    # 2. Stop-and-go stutter episodes:
    #    A stutter = bus slows below 1.2 m/s, accelerates back above 0.8 m/s (or brake releases),
    #    and brakes hard (brk > 0.15) again within 5.0 s while NOT in stop_mgr DWELL and moving < 6 m.
    stutter_events = []
    in_brk = False
    last_brk_t = -99.0
    last_brk_s = -99.0
    last_brk_src = ""
    for i in range(1, len(rows)):
        is_hard = brk[i] > 0.12 and bsrc[i] not in ("stop_mgr", "hold(stop_mgr)")
        if is_hard and not in_brk:
            if (t[i] - last_brk_t) < 5.0 and abs(s[i] - last_brk_s) < 8.0 and v[i] < 2.8:
                stutter_events.append(dict(t=round(float(t[i]), 2), s=round(float(s[i]), 1),
                                           v=round(float(v[i]), 2), src=bsrc[i]))
            last_brk_t = float(t[i])
            last_brk_s = float(s[i])
            last_brk_src = bsrc[i]
        in_brk = is_hard

    # 3. Pre-stop false pedestrian emergency brakes (ped brake > 0.25 within [s_stop - 22m, s_stop + 2m])
    pre_stop_ped_brakes = []
    stop_map = stop_route_s or {}
    for sid, ss in stop_map.items():
        hit = False
        for i in range(len(rows)):
            if (ss - 22.0) <= s[i] <= (ss + 2.0) and bsrc[i] == "ped" and brk[i] > 0.25:
                hit = True
                pre_stop_ped_brakes.append(dict(stop=sid, t=round(float(t[i]), 1), s=round(float(s[i]), 1), brk=round(float(brk[i]), 2)))
                break

    # 4. Cornering speed retention (when |steer| > 0.14 and not near stop/ped/lead/tl)
    corner_speeds = []
    in_c = False
    c_vs = []
    for i in range(len(rows)):
        near_stop = any(-18.0 <= (ss - s[i]) <= 5.0 for ss in stop_map.values())
        blocked = bsrc[i] in ("ped", "lead", "tl", "stop_mgr") or vsrc[i] in ("ped", "lead", "tl", "stop")
        if abs(st[i]) > 0.14 and not near_stop and not blocked and v[i] > 1.5:
            in_c = True
            c_vs.append(float(v[i]))
        else:
            if in_c and len(c_vs) >= 8:
                corner_speeds.append(min(c_vs) * 3.6)
            in_c = False
            c_vs = []

    # 5. Brake frame breakdown by source
    bcounts = {}
    for i in range(len(rows)):
        if brk[i] > 0.05:
            k = bsrc[i] or "unknown"
            bcounts[k] = bcounts.get(k, 0) + 1

    moving_mask = v > 0.3
    lat_arr = np.abs(np.array([float(r.get("gt_lat_m") or 0.0) for r in rows], float))
    str_mask = (np.abs(st) < 0.06) & (v > 2.0)
    mv_st = v > 1.0
    dst = np.diff(st) / dt
    dst_mv = dst[mv_st[:-1]] if mv_st[:-1].any() else dst
    ds_sig = np.diff(st)
    ds_sig = ds_sig[np.abs(ds_sig) > 0.015]
    st_rev = int(np.sum(np.diff(np.sign(ds_sig)) != 0)) if len(ds_sig) > 2 else 0
    dur_min = max(float(t[-1]) / 60.0, 0.1)
    # Physical hard-deceleration spikes (dv/dt < -4.0 m/s^2, distinct > 1.5 s apart)
    a_raw = np.diff(v) / dt
    hard_spikes = []
    for i in range(len(a_raw)):
        if a_raw[i] < -4.0:
            if not hard_spikes or (float(t[i + 1]) - hard_spikes[-1]) > 1.5:
                hard_spikes.append(float(t[i + 1]))
    return dict(
        sim_time_s=round(float(t[-1]), 1),
        avg_speed_kmh=round(float(v.mean() * 3.6), 2),
        avg_moving_speed_kmh=round(float(v[moving_mask].mean() * 3.6), 2) if moving_mask.any() else 0.0,
        mean_abs_accel=round(float(np.abs(a).mean()), 3),
        p95_abs_accel=round(float(np.percentile(np.abs(a), 95)), 3),
        rms_jerk_ms3=round(float(np.sqrt(np.mean(j * j))), 2),
        p95_abs_jerk_ms3=round(float(np.percentile(np.abs(j), 95)), 2),
        straight_lat_m=round(float(lat_arr[str_mask].mean()), 3) if str_mask.any() else None,
        steer_rate_rms=round(float(np.sqrt(np.mean(dst_mv * dst_mv))), 3) if len(dst_mv) else 0.0,
        steer_rev_per_min=round(st_rev / dur_min, 1),
        hard_decel_spikes=len(hard_spikes),
        chatter_switches=int(chatter),
        stutter_count=len(stutter_events),
        stutter_samples=stutter_events[:15],
        pre_stop_ped_aeb=len(pre_stop_ped_brakes),
        pre_stop_ped_stops=[x["stop"] for x in pre_stop_ped_brakes],
        corner_count=len(corner_speeds),
        corner_vmin_mean_kmh=round(float(np.mean(corner_speeds)), 1) if corner_speeds else None,
        corner_vmin_min_kmh=round(float(np.min(corner_speeds)), 1) if corner_speeds else None,
        brake_frames_by_src=bcounts,
    )


def compute_fsd_score(res, comfort):
    """Objective 0-100 FSD score with strict penalty breakdown."""
    bd = {}

    # 1. Safety & Completion (30 pts)
    s_safe = 0.0
    if res.get("route_complete"):
        s_safe += 12.0
    if not res.get("collision"):
        s_safe += 10.0
    if len(res.get("static_contact") or []) == 0:
        s_safe += 5.0
    if res.get("tl_red_run") is False:
        s_safe += 3.0
    tl_fp = int(res.get("tl_false_stops") or 0)
    tl_tmo = int(res.get("tl_timeout_holds") or 0)
    s_safe = max(0.0, s_safe - min(6.0, 1.5 * tl_fp) - min(4.0, 2.0 * tl_tmo))
    bd["safety_30"] = round(s_safe, 2)

    # 2. Smoothness & Zero-Stutter (30 pts)
    unb = int(res.get("unnecessary_brakes", 99))
    stut = int(comfort.get("stutter_count", 99))
    chat = int(comfort.get("chatter_switches", 999))
    jerk = float(comfort.get("rms_jerk_ms3", 99.0))
    c_spd = comfort.get("corner_vmin_mean_kmh") or 10.0

    p_unb = max(0.0, 8.0 * (1.0 - unb / 10.0))          # 0 unb -> 8 pts, >=10 -> 0
    p_stut = max(0.0, 8.0 * (1.0 - stut / 5.0))         # 0 stutters -> 8 pts, >=5 -> 0
    p_chat = max(0.0, 6.0 * (1.0 - max(0, chat - 15) / 60.0))  # <=15 -> 6 pts
    p_jerk = max(0.0, 4.0 * (1.0 - max(0.0, jerk - 4.0) / 16.0))
    p_corn = max(0.0, min(4.0, 4.0 * (c_spd - 10.0) / 7.0))    # >=17 km/h -> 4 pts
    bd["smoothness_30"] = round(p_unb + p_stut + p_chat + p_jerk + p_corn, 2)

    # 3. Bus Stops & Clean Boarding (15 pts)
    stops = res.get("stops") or []
    stops_ok = sum(
        1 for st_ in stops
        if not st_.get("skipped") and not st_.get("incomplete")
        and st_.get("stop_err_m") is not None and abs(float(st_["stop_err_m"])) <= 2.0
        and abs(float(st_.get("stop_gt_lat_m", 0.0))) <= 1.75
    )
    errs = [abs(float(st_["stop_err_m"])) for st_ in stops if st_.get("stop_err_m") is not None]
    mae = float(np.mean(errs)) if errs else 9.9
    sc_sum = res.get("route9_scenarios") or {}
    board = sc_sum.get("boarding") or {}
    b_ratio = float(board.get("boarded", 0)) / max(1, int(board.get("spawned", 1)))
    premature = int(board.get("premature_moves", 0))
    dup_sh = int(sc_sum.get("duplicate_shelters", 0))
    pre_ped = int(comfort.get("pre_stop_ped_aeb", 0))
    n_stops_tot = max(1, len(stops))
    p_stop = 6.0 * (stops_ok / float(n_stops_tot)) + max(0.0, 3.0 * (1.0 - mae / 1.5)) + 3.0 * b_ratio
    p_stop += (1.5 if premature == 0 else 0.0) + (1.5 if dup_sh == 0 and pre_ped == 0 else 0.0)
    bd["stops_boarding_15"] = round(min(15.0, p_stop), 2)

    # 4. Lateral Tracking Precision (15 pts)
    mlat = float(res["mean_lat_err_m"]) if res.get("mean_lat_err_m") is not None else 2.0
    p95 = float(res["p95_lat_err_m"]) if res.get("p95_lat_err_m") is not None else 4.0
    ww = float(res["wrong_way_s"]) if res.get("wrong_way_s") is not None else 20.0
    p_mlat = max(0.0, 6.0 * (1.0 - max(0.0, mlat - 0.25) / 0.55))
    p_p95 = max(0.0, 5.0 * (1.0 - max(0.0, p95 - 1.0) / 1.5))
    p_ww = max(0.0, 4.0 * (1.0 - ww / 12.0))
    bd["lateral_15"] = round(p_mlat + p_p95 + p_ww, 2)

    # 5. Scenarios & Realtime FPS (10 pts)
    sc_pass = int(sc_sum.get("passed", 0))
    sc_tot = max(1, int(sc_sum.get("total", 9)))
    fps = float(res.get("ctl_fps_mean") or 0.0)
    p_sc = 7.0 * (sc_pass / sc_tot)
    p_fps = max(0.0, min(3.0, 3.0 * (fps - 8.0) / 6.0))
    bd["scenarios_fps_10"] = round(p_sc + p_fps, 2)

    total = round(sum(bd.values()), 1)
    bd["total_100"] = total
    return bd


def compute_fsd_strict_score(res, comfort):
    """Anti-gaming completion-weighted diagnostic score (fsd_v2_strict).

    Keeps legacy compute_fsd_score() 100% unchanged for apples-to-apples historical comparison,
    while eliminating the early-abort score-floor loophole by:
      - weighting non-safety continuous categories (smoothness_30, lateral_15, stops_boarding_15, fps_3)
        by completion_ratio = min(1.0, s_reached / route_len) whenever not route_complete,
      - zeroing the +3.0 tl_red_run bonus whenever tl_red_seen == 0,
      - flagging strict_pass ONLY if route_complete and not collision and static_contact == 0
        and tl_red_runs == 0 and tl_false_stops == 0 and stops_ok == 9.
    """
    base = compute_fsd_score(res, comfort)
    route_complete = bool(res.get("route_complete"))
    route_len = max(1.0, float(res.get("route_len_m") or 1867.6))
    s_reached = float(res.get("s_reached_m") or 0.0)
    completion_ratio = 1.0 if route_complete else min(1.0, max(0.0, s_reached / route_len))

    # 1. Safety (30 pts): require at least one observed red light to earn the +3.0 red-light compliance bonus
    s_safe = 0.0
    if route_complete:
        s_safe += 12.0
    if not res.get("collision"):
        s_safe += 10.0
    static_cnt = len(res.get("static_contact") or [])
    if static_cnt == 0:
        s_safe += 5.0
    tl_red_seen = int(res.get("tl_red_seen") or 0)
    if res.get("tl_red_run") is False and tl_red_seen > 0:
        s_safe += 3.0
    tl_fp = int(res.get("tl_false_stops") or 0)
    tl_tmo = int(res.get("tl_timeout_holds") or 0)
    s_safe = max(0.0, s_safe - min(6.0, 1.5 * tl_fp) - min(4.0, 2.0 * tl_tmo))
    safety_30 = round(s_safe, 2)

    # 2-4. Non-safety continuous categories weighted by completion_ratio on incomplete runs
    smoothness_30 = round(float(base["smoothness_30"]) * completion_ratio, 2)
    stops_boarding_15 = round(float(base["stops_boarding_15"]) * completion_ratio, 2)
    lateral_15 = round(float(base["lateral_15"]) * completion_ratio, 2)

    # 5. Scenarios (7 pts) + completion-weighted FPS (3 pts)
    sc_sum = res.get("route9_scenarios") or {}
    sc_pass = int(sc_sum.get("passed", 0))
    sc_tot = max(1, int(sc_sum.get("total", 9)))
    fps = float(res.get("ctl_fps_mean") or 0.0)
    p_sc = 7.0 * (sc_pass / sc_tot)
    p_fps_raw = max(0.0, min(3.0, 3.0 * (fps - 8.0) / 6.0))
    fps_3 = round(p_fps_raw * completion_ratio, 2)
    scenarios_fps_10 = round(p_sc + p_fps_raw * completion_ratio, 2)

    stops = res.get("stops") or []
    stops_ok = sum(
        1 for st_ in stops
        if not st_.get("skipped") and not st_.get("incomplete")
        and st_.get("stop_err_m") is not None and abs(float(st_["stop_err_m"])) <= 2.0
        and abs(float(st_.get("stop_gt_lat_m", 0.0))) <= 1.75
    )
    tl_red_runs = int(res.get("tl_red_runs") or 0)
    strict_pass = bool(
        route_complete
        and not res.get("collision")
        and static_cnt == 0
        and tl_red_runs == 0
        and not bool(res.get("tl_red_run"))
        and tl_fp == 0
        and stops_ok == 9
    )

    total = round(safety_30 + smoothness_30 + stops_boarding_15 + lateral_15 + scenarios_fps_10, 1)
    return dict(
        safety_30=safety_30,
        smoothness_30=smoothness_30,
        stops_boarding_15=stops_boarding_15,
        lateral_15=lateral_15,
        scenarios_7=round(p_sc, 2),
        fps_3=fps_3,
        scenarios_fps_10=scenarios_fps_10,
        completion_ratio=round(completion_ratio, 4),
        stops_ok=stops_ok,
        strict_pass=strict_pass,
        total_100=total,
    )


def format_fsd_md(tag, reps_res):
    lines = [
        f"# ROAD FSD-Grade Benchmark ({tag})",
        "",
        "| rep | FSD Score | fsd_v2_strict | complete | coll/stat | tl_red (S/R) | tl_false (n/s/tmo) | stops<=2m (MAE) | scen PASS | unb | stut | rms/p95 jerk | hardSpk | stRMS/rev | mean/p95/str lat | ww s | FPS |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(reps_res, 1):
        cf = r.get("fsd_comfort") or {}
        sc = r.get("fsd_score") or {}
        st_sc = r.get("fsd_v2_strict") or compute_fsd_strict_score(r, cf)
        stops = r.get("stops") or []
        stops_ok = sum(
            1 for s in stops
            if not s.get("skipped") and not s.get("incomplete")
            and s.get("stop_err_m") is not None and abs(float(s["stop_err_m"])) <= 2.0
            and abs(float(s.get("stop_gt_lat_m", 0.0))) <= 1.75
        )
        errs = [abs(float(s["stop_err_m"])) for s in stops if s.get("stop_err_m") is not None]
        stops_mae = cf.get("stops_mae_m")
        if stops_mae is None and errs:
            stops_mae = round(float(np.mean(errs)), 2)
        r9 = r.get("route9_scenarios") or {}
        tl_txt = f"{r.get('tl_red_stops', '-')}/{r.get('tl_red_runs', '-')}" if r.get("tl_red_run") is not None else "N/A"
        tl_fp_txt = f"{r.get('tl_false_stops', 0)}/{r.get('tl_false_brake_s', 0)}s/{r.get('tl_timeout_holds', 0)}" if r.get("tl_false_stops") is not None else "N/A"
        mae_txt = f"{stops_mae:.2f}m" if stops_mae is not None else "-"
        sp_txt = "PASS" if st_sc.get("strict_pass") else "FAIL"
        lines.append(
            f"| {i} | **{sc.get('total_100', 0):.1f}/100** | **{st_sc.get('total_100', 0):.1f}/100 ({sp_txt})** | {int(bool(r.get('route_complete')))} | "
            f"{int(bool(r.get('collision')))}/{len(r.get('static_contact') or [])} | {tl_txt} | {tl_fp_txt} | "
            f"{stops_ok}/{max(1, len(stops))} ({mae_txt}) | {r9.get('passed', 0)}/{r9.get('total', 9)} | "
            f"{r.get('unnecessary_brakes', '-')} | {cf.get('stutter_count', '-')} | "
            f"{cf.get('rms_jerk_ms3', '-')}/{cf.get('p95_abs_jerk_ms3', '-')} | "
            f"{cf.get('hard_decel_spikes', '-')} | {cf.get('steer_rate_rms', '-')}/{cf.get('steer_rev_per_min', '-')} | "
            f"{r.get('mean_lat_err_m', '-')}/{r.get('p95_lat_err_m', '-')}/{cf.get('straight_lat_m', '-')} | "
            f"{r.get('wrong_way_s', '-')} | {r.get('ctl_fps_mean', '-')} |"
        )
    last = reps_res[-1]
    lines += ["", "## Score Breakdown (Latest Rep)", ""]
    for k, v in (last.get("fsd_score") or {}).items():
        lines.append(f"- `{k}`: **{v}**")
    st_last = last.get("fsd_v2_strict")
    if st_last:
        lines += ["", "## Strict Anti-Gaming Diagnostic (`fsd_v2_strict`)", ""]
        for k, v in st_last.items():
            lines.append(f"- `{k}`: **{v}**")
    cf = last.get("fsd_comfort") or {}
    if cf.get("brake_frames_by_src"):
        lines += ["", f"- `brake_frames_by_src`: `{cf['brake_frames_by_src']}`"]
    if cf.get("stutter_samples"):
        lines += [f"- `stutter_samples`: `{cf['stutter_samples']}`"]
    if cf.get("pre_stop_ped_stops"):
        lines += [f"- `pre_stop_ped_stops`: `{cf['pre_stop_ped_stops']}`"]
    lines += ["", "## Latest Rep — 9 Bus Stops", "", "| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |", "|---|---|---|---|---|---|---|---|"]
    b_stops = ((last.get("route9_scenarios") or {}).get("boarding") or {}).get("stops") or {}
    for s in last.get("stops") or []:
        sid = s["id"]
        bs = b_stops.get(sid)
        btxt = f"{bs['boarded']}/{bs['spawned']}" if bs else "-"
        st = "SKIPPED" if s.get("skipped") else ("INCOMPLETE" if s.get("incomplete") else ("PASS" if abs(float(s.get("stop_err_m", 99))) <= 2.0 else "ERR>2m"))
        lines.append(f"| {sid} | {s.get('stop_err_m', '-')} | {s.get('stop_gt_lat_m', '-')} | {s.get('vision', False)} | {s.get('right_cam', False)} | {s.get('dwell_s', '-')} | {btxt} | {st} |")
    lines += ["", "## Latest Rep — 9 Scenarios", "", "| code | scenario | loc | status | metric |", "|---|---|---|---|---|"]
    for code, info in ((last.get("route9_scenarios") or {}).get("scenarios") or {}).items():
        metric = [f"{k}={info[k]}" for k in ("min_dist_m", "min_gap_m", "stop_err_m", "brake_reacted", "boarded", "ttc_trigger_s", "stutters", "reason") if k in info and info[k] is not None]
        lines.append(f"| {code} | {info.get('title')} | {info.get('loc')} | {info.get('status')} | {', '.join(metric) or '-'} |")
    return "\n".join(lines) + "\n"


def main():
    default_stop = "onnx" if os.path.isfile(os.path.join(REPO, "models", "busstop_det.onnx")) else "none"
    ap = argparse.ArgumentParser(description="Run FSD-grade quantitative benchmark for ROAD route9")
    ap.add_argument("--tag", default="fsd")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--dump", type=int, default=0)
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--stop_det", default=default_stop, choices=["none", "cv", "onnx", "onnx_front"])
    ap.add_argument("--no_real_signals", action="store_true")
    ap.add_argument("--weather", default=None)
    ap.add_argument("--npc_vehicles", type=int, default=0)
    ap.add_argument("--npc_walkers", type=int, default=0)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--stop_hint_noise", type=float, default=0.0)
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "carla"))
    a = ap.parse_args()
    opts = a.opt or ["preset=hybrid_c_active"]
    real_sig = not a.no_real_signals
    cleanup_carla_world()
    reps_res = []
    for i in range(a.reps):
        print(f"=== FSD Benchmark {a.tag} rep {i + 1}/{a.reps} (stop_det={a.stop_det}, real_signals={real_sig}, weather={a.weather}, npc={a.npc_vehicles}/{a.npc_walkers}, laps={a.laps}) ===", flush=True)
        res = run_once(sys.executable, a.out, opts, dump_n=a.dump, real_signals=real_sig, stop_det=a.stop_det,
                       weather=a.weather, npc_vehicles=a.npc_vehicles, npc_walkers=a.npc_walkers,
                       laps=a.laps, stop_hint_noise=a.stop_hint_noise)
        csv_p = os.path.join(res.get("dump") or "", "frames.csv")
        comfort = analyze_frames_csv(csv_p, res.get("stop_route_s"), res.get("route9_scenarios"))
        stop_errs = [abs(float(st_["stop_err_m"])) for st_ in (res.get("stops") or []) if st_.get("stop_err_m") is not None]
        if stop_errs:
            comfort["stops_mae_m"] = round(float(np.mean(stop_errs)), 2)
        res["fsd_comfort"] = comfort
        res["fsd_score"] = compute_fsd_score(res, comfort)
        res["fsd_v2_strict"] = compute_fsd_strict_score(res, comfort)
        reps_res.append(res)
        if "error" in res:
            cleanup_carla_world()
    jp = os.path.join(a.out, f"bench_fsd_{a.tag}.json")
    mp = os.path.join(a.out, f"bench_fsd_{a.tag}.md")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(dict(tag=a.tag, opts=opts, reps=reps_res), f, indent=2, ensure_ascii=False)
    md = format_fsd_md(a.tag, reps_res)
    with open(mp, "w", encoding="utf-8") as f:
        f.write(md)
    print(md, flush=True)
    print("FSD_BENCHMARK_SAVED", jp, mp, flush=True)


if __name__ == "__main__":
    main()
