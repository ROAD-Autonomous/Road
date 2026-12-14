"""Track D Multi-Seed + Random Dynamic NPC + Mid-Drive Live Weather Transition Stress Harness.

Eliminates fixed-seed overfitting concerns by testing ROAD autonomous bus under:
  1. --mode multiseed:
     Core 4 environments (ClearNoon, ClearNight, MidRainyNight, HardRainNight)
     x 3 independent seeds with random background traffic (--npc_vehicles 12 --npc_walkers 24)
     + route9 9-scenario suite + real traffic signals + 3-camera vision.
     Records pass rate, mean/min/max fsd_v2_strict, collisions, static contacts,
     red-light compliance/violations, legal RTOR passes, and RTOR HOLD_CROSS_VEH yields.
  2. --mode weather_transition:
     Full 1-lap route9 run with --live_control performing real-time mid-drive weather
     and day-to-night transitions:
       s=0m ClearNoon -> s=450m WetNoon -> s=900m HardRainNoon
       -> s=1300m ClearNight (street/headlights ON) -> s=1600m HardRainNight
     Verifies zero crash, zero steering spike across transitions, stable CPU FPS,
     all transitions applied, full route completion, and zero stray actors.
  3. --mode all:
     Runs both weather_transition and multiseed, writing a combined report.

Uses immutable eval.benchmark_fsd.{analyze_frames_csv, compute_fsd_score, compute_fsd_strict_score}
without modifying eval/benchmark_fsd.py.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from eval.benchmark_fsd import (
    analyze_frames_csv,
    compute_fsd_score,
    compute_fsd_strict_score,
)
from eval.benchmark_road import cleanup_carla_world


CORE_WEATHERS = ("ClearNoon", "ClearNight", "MidRainyNight", "HardRainNight")
DEFAULT_SEEDS = (101, 202, 303)
DEFAULT_NPC_VEHICLES = 12
DEFAULT_NPC_WALKERS = 24

# (trigger_s_m, preset_name, expect_night_lights)
WEATHER_TRANSITION_SCHEDULE = [
    (0.0, "ClearNoon", False),
    (450.0, "WetNoon", False),
    (900.0, "HardRainNoon", False),
    (1300.0, "ClearNight", True),
    (1600.0, "HardRainNight", True),
]


def _http_json(url: str, payload: dict | None = None, timeout: float = 5.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=("POST" if payload is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _subproc_env() -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("ROAD_FAST_HEADLESS", "1")
    return env


def _count_stops_ok(res: dict) -> int:
    stops = res.get("stops") or []
    return sum(
        1
        for st_ in stops
        if not st_.get("skipped")
        and not st_.get("incomplete")
        and st_.get("stop_err_m") is not None
        and abs(float(st_["stop_err_m"])) <= 2.0
        and abs(float(st_.get("stop_gt_lat_m", 0.0))) <= 1.75
    )


def _extract_rtor_cross_veh_holds(res: dict) -> int:
    """Extract RTOR HOLD_CROSS_VEH yield count from carla_run result JSON."""
    for key in ("tl_rtor_cross_veh_holds", "rtor_cross_veh_holds"):
        val = res.get(key)
        if val is not None:
            return int(val)
    sv = res.get("side_vision") or {}
    if sv.get("rtor_cross_veh_holds") is not None:
        return int(sv["rtor_cross_veh_holds"])
    return 0


def _score_result(res: dict) -> dict:
    """Attach immutable fsd_comfort, fsd_score, and fsd_v2_strict to a carla_run result dict."""
    csv_p = os.path.join(res.get("dump") or "", "frames.csv")
    comfort = analyze_frames_csv(csv_p, res.get("stop_route_s"), res.get("route9_scenarios"))
    stop_errs = [
        abs(float(st_["stop_err_m"]))
        for st_ in (res.get("stops") or [])
        if st_.get("stop_err_m") is not None
    ]
    if stop_errs:
        comfort["stops_mae_m"] = round(float(np.mean(stop_errs)), 2)
    res["fsd_comfort"] = comfort
    res["fsd_score"] = compute_fsd_score(res, comfort)
    res["fsd_v2_strict"] = compute_fsd_strict_score(res, comfort)
    res["stops_ok"] = _count_stops_ok(res)
    res["rtor_cross_veh_holds"] = _extract_rtor_cross_veh_holds(res)
    return res


def run_stress_lap(
    py_exe: str,
    out_dir: str,
    opts: list[str],
    *,
    weather: str,
    seed: int = 0,
    npc_vehicles: int = DEFAULT_NPC_VEHICLES,
    npc_walkers: int = DEFAULT_NPC_WALKERS,
    dump_n: int = 200,
    real_signals: bool = True,
    stop_det: str = "onnx",
    timeout_s: float = 2400.0,
) -> dict:
    """Run one full route9 closed-loop lap with explicit seed and dynamic NPC traffic."""
    os.makedirs(out_dir, exist_ok=True)
    cleanup_carla_world()
    before = set(glob.glob(os.path.join(out_dir, "carla_*.json")))
    cmd = [
        py_exe, "-m", "eval.carla_run",
        "--rows", "route9",
        "--large_map",
        "--route9_scen9",
        "--strict_gt",
        "--quad_cam",
        "--seed", str(int(seed)),
        "--npc_seed", str(int(seed)),
        "--weather", str(weather),
        "--out", out_dir,
    ]
    if real_signals:
        cmd.append("--real_signals")
    if stop_det and stop_det != "none":
        cmd += ["--stop_det", stop_det]
    if int(npc_vehicles or 0) > 0:
        cmd += ["--npc_vehicles", str(int(npc_vehicles))]
    if int(npc_walkers or 0) > 0:
        cmd += ["--npc_walkers", str(int(npc_walkers))]
    if int(dump_n or 0) > 0:
        cmd += ["--dump", str(int(dump_n))]
    for o in opts:
        cmd += ["--opt", o]
    if not real_signals:
        cmd += ["--opt", "tlight=false"]

    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=REPO,
        env=_subproc_env(),
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    elapsed = round(time.time() - t0, 1)
    stray_after = cleanup_carla_world()

    after = set(glob.glob(os.path.join(out_dir, "carla_*.json")))
    new_files = sorted(after - before)
    if not new_files:
        raise RuntimeError(
            f"carla_run (weather={weather}, seed={seed}) exited with rc={proc.returncode} without writing JSON"
        )
    with open(new_files[-1], encoding="utf-8") as f:
        data = json.load(f)
    res = data["results"][0]
    res["wall_time_s"] = elapsed
    res["raw_json"] = os.path.basename(new_files[-1])
    res["stray_after_cleanup"] = int(stray_after)
    res["carla_run_rc"] = int(proc.returncode)
    return _score_result(res)


def _safety_pass(res: dict) -> bool:
    return bool(
        res.get("route_complete")
        and not res.get("collision")
        and len(res.get("static_contact") or []) == 0
        and int(res.get("tl_red_runs") or 0) == 0
        and not bool(res.get("tl_red_run"))
    )


def summarize_multiseed(runs: list[dict]) -> dict:
    """Aggregate pass rates, score statistics, safety totals, and RTOR yields."""
    def _agg(subset: list[dict]) -> dict:
        n = len(subset)
        if n == 0:
            return dict(runs=0)
        strict_scores = [float((x["result"].get("fsd_v2_strict") or {}).get("total_100", 0.0)) for x in subset]
        legacy_scores = [float((x["result"].get("fsd_score") or {}).get("total_100", 0.0)) for x in subset]
        strict_passes = sum(1 for x in subset if (x["result"].get("fsd_v2_strict") or {}).get("strict_pass"))
        safety_passes = sum(1 for x in subset if _safety_pass(x["result"]))
        completed = sum(1 for x in subset if x["result"].get("route_complete"))
        collisions = sum(int(bool(x["result"].get("collision"))) for x in subset)
        static_contacts = sum(len(x["result"].get("static_contact") or []) for x in subset)
        red_runs = sum(int(x["result"].get("tl_red_runs") or 0) for x in subset)
        red_stops = sum(int(x["result"].get("tl_red_stops") or 0) for x in subset)
        tl_false = sum(int(x["result"].get("tl_false_stops") or 0) for x in subset)
        rtor_ok = sum(int(x["result"].get("tl_rtor_ok") or 0) for x in subset)
        rtor_cross_holds = sum(_extract_rtor_cross_veh_holds(x["result"]) for x in subset)
        mlats = [float(x["result"]["mean_lat_err_m"]) for x in subset if x["result"].get("mean_lat_err_m") is not None]
        p95s = [float(x["result"]["p95_lat_err_m"]) for x in subset if x["result"].get("p95_lat_err_m") is not None]
        fps_vals = [float(x["result"]["ctl_fps_mean"]) for x in subset if x["result"].get("ctl_fps_mean") is not None]
        return dict(
            runs=n,
            completed=completed,
            strict_pass=strict_passes,
            strict_pass_rate=round(strict_passes / n, 4),
            safety_pass=safety_passes,
            safety_pass_rate=round(safety_passes / n, 4),
            mean_fsd_v2_strict=round(float(np.mean(strict_scores)), 2),
            min_fsd_v2_strict=round(float(np.min(strict_scores)), 2),
            max_fsd_v2_strict=round(float(np.max(strict_scores)), 2),
            mean_fsd_legacy=round(float(np.mean(legacy_scores)), 2),
            collisions=collisions,
            static_contacts=static_contacts,
            tl_red_stops=red_stops,
            tl_red_runs=red_runs,
            tl_false_stops=tl_false,
            tl_rtor_ok=rtor_ok,
            rtor_cross_veh_holds=rtor_cross_holds,
            mean_lat_err_m=round(float(np.mean(mlats)), 3) if mlats else None,
            max_p95_lat_err_m=round(float(np.max(p95s)), 3) if p95s else None,
            mean_ctl_fps=round(float(np.mean(fps_vals)), 1) if fps_vals else None,
            min_ctl_fps=round(float(np.min(fps_vals)), 1) if fps_vals else None,
        )

    by_weather = {}
    for w in dict.fromkeys(x["weather"] for x in runs):
        by_weather[w] = _agg([x for x in runs if x["weather"] == w])
    return dict(overall=_agg(runs), by_weather=by_weather)


def analyze_weather_transition_frames(
    csv_path: str,
    transitions: list[dict],
    *,
    window_s: float = 2.0,
    spike_1tick_rad: float = 0.22,
) -> dict:
    """Inspect frames.csv around each live weather flip for steering spikes and tracking stability."""
    if not csv_path or not os.path.isfile(csv_path):
        return dict(available=False, per_transition=[], zero_steering_spike=False)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 5:
        return dict(available=False, per_transition=[], zero_steering_spike=False)

    t = np.array([float(r["t"]) for r in rows], dtype=float)
    s = np.array([float(r.get("route_s") or 0.0) for r in rows], dtype=float)
    st = np.array([float(r.get("steer_rad") or 0.0) for r in rows], dtype=float)
    v = np.array([float(r.get("v") or 0.0) for r in rows], dtype=float)
    lat = np.abs(np.array([float(r.get("gt_lat_m") or 0.0) for r in rows], dtype=float))

    dt_arr = np.maximum(np.diff(t), 1e-3)
    dst_abs = np.abs(np.diff(st))
    st_rate = dst_abs / dt_arr

    per_trans = []
    any_spike = False
    max_jump_all = 0.0
    max_rate_all = 0.0

    for tr in transitions:
        s_trig = float(tr.get("trigger_s_m", 0.0))
        if s_trig <= 0.0:
            continue
        t_center = tr.get("applied_sim_t")
        if t_center is None:
            idxs = np.where(s >= s_trig)[0]
            if len(idxs) == 0:
                per_trans.append(dict(
                    preset=tr.get("preset"),
                    trigger_s_m=s_trig,
                    matched=False,
                    spike_detected=False,
                ))
                continue
            t_center = float(t[idxs[0]])
        else:
            t_center = float(t_center)

        mask = (t[:-1] >= (t_center - window_s)) & (t[1:] <= (t_center + window_s))
        if not np.any(mask):
            per_trans.append(dict(
                preset=tr.get("preset"),
                trigger_s_m=s_trig,
                t_center_s=round(t_center, 2),
                matched=False,
                spike_detected=False,
            ))
            continue

        jump = float(np.max(dst_abs[mask]))
        rate = float(np.max(st_rate[mask]))
        win_idx = np.where((t >= (t_center - window_s)) & (t <= (t_center + window_s)))[0]
        max_lat = float(np.max(lat[win_idx])) if len(win_idx) else 0.0
        min_v = float(np.min(v[win_idx])) if len(win_idx) else 0.0
        spiked = bool(jump > spike_1tick_rad)
        any_spike = any_spike or spiked
        max_jump_all = max(max_jump_all, jump)
        max_rate_all = max(max_rate_all, rate)
        per_trans.append(dict(
            preset=tr.get("preset"),
            trigger_s_m=s_trig,
            t_center_s=round(t_center, 2),
            matched=True,
            max_1tick_steer_jump_rad=round(jump, 4),
            max_steer_rate_rads=round(rate, 3),
            max_abs_lat_m=round(max_lat, 3),
            min_v_mps=round(min_v, 2),
            spike_detected=spiked,
        ))

    return dict(
        available=True,
        window_s=window_s,
        spike_1tick_rad_thresh=spike_1tick_rad,
        max_1tick_steer_jump_rad=round(max_jump_all, 4),
        max_steer_rate_rads=round(max_rate_all, 3),
        zero_steering_spike=(not any_spike),
        per_transition=per_trans,
    )


def run_weather_transition_stress(
    py_exe: str,
    out_dir: str,
    opts: list[str],
    *,
    port: int = 8767,
    dump_n: int = 200,
    stop_det: str = "onnx",
    schedule: list[tuple[float, str, bool]] | None = None,
    npc_vehicles: int = 0,
    npc_walkers: int = 0,
    seed: int = 404,
    timeout_s: float = 2400.0,
) -> dict:
    """Run 1 full lap of route9 while dynamically switching weather mid-drive via --live_control."""
    os.makedirs(out_dir, exist_ok=True)
    cleanup_carla_world()
    sched = list(schedule or WEATHER_TRANSITION_SCHEDULE)
    init_preset = sched[0][1]
    before = set(glob.glob(os.path.join(out_dir, "carla_*.json")))

    cmd = [
        py_exe, "-m", "eval.carla_run",
        "--rows", "route9",
        "--large_map",
        "--route9_scen9",
        "--strict_gt",
        "--quad_cam",
        "--real_signals",
        "--stop_det", stop_det,
        "--weather", init_preset,
        "--seed", str(int(seed)),
        "--npc_seed", str(int(seed)),
        "--live_control",
        "--live_control_port", str(int(port)),
        "--out", out_dir,
    ]
    if int(npc_vehicles or 0) > 0:
        cmd += ["--npc_vehicles", str(int(npc_vehicles))]
    if int(npc_walkers or 0) > 0:
        cmd += ["--npc_walkers", str(int(npc_walkers))]
    if int(dump_n or 0) > 0:
        cmd += ["--dump", str(int(dump_n))]
    for o in opts:
        cmd += ["--opt", o]

    base_url = f"http://127.0.0.1:{int(port)}"
    t_start = time.time()
    proc = subprocess.Popen(
        cmd,
        cwd=REPO,
        env=_subproc_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out_chunks: list[str] = []

    def _drain_stdout():
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    out_chunks.append(line)
        except Exception:
            pass

    drain_th = threading.Thread(target=_drain_stdout, daemon=True)
    drain_th.start()

    transitions: list[dict] = []
    fps_samples: list[float] = []
    wall_fps_samples: list[float] = []
    live_errors: list[str] = []
    applied_idx = 0

    try:
        # 1. Wait for LiveControlServer readiness
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                break
            try:
                code, st = _http_json(f"{base_url}/api/live/status", timeout=3.0)
                if code == 200 and st.get("ok"):
                    ready = True
                    w0 = st.get("weather") or {}
                    tel0 = st.get("telemetry") or {}
                    transitions.append(dict(
                        trigger_s_m=float(sched[0][0]),
                        preset=init_preset,
                        expect_night=bool(sched[0][2]),
                        posted=True,
                        verified=True,
                        applied_sim_t=tel0.get("sim_time_s", 0.0),
                        applied_s_m=tel0.get("s_m", 0.0),
                        is_night=bool(w0.get("is_night")),
                        lights_on=bool(w0.get("lights_on")),
                        ctl_fps=tel0.get("ctl_fps"),
                    ))
                    applied_idx = 1
                    print(f"  [WEATHER_STRESS] ready: {json.dumps(transitions[-1])}", flush=True)
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"LiveControlServer did not start on {base_url} (proc rc={proc.poll()})")

        # 2. Poll telemetry until lap finishes; fire scheduled weather transitions as ego crosses trigger_s_m
        pending_verify = None
        last_sample_t = 0.0
        while proc.poll() is None:
            if (time.time() - t_start) > timeout_s:
                proc.terminate()
                raise TimeoutError(f"Weather transition stress lap exceeded {timeout_s:.0f}s")
            try:
                _, st = _http_json(f"{base_url}/api/live/status", timeout=3.0)
            except Exception:
                time.sleep(0.4)
                continue

            tel = st.get("telemetry") or {}
            w_cur = st.get("weather") or {}
            if st.get("last_error"):
                err_txt = str(st["last_error"])
                if not live_errors or live_errors[-1] != err_txt:
                    live_errors.append(err_txt)

            now_wall = time.time()
            if (now_wall - last_sample_t) >= 2.0:
                last_sample_t = now_wall
                if tel.get("ctl_fps") is not None:
                    fps_samples.append(float(tel["ctl_fps"]))
                if tel.get("wall_fps") is not None:
                    wall_fps_samples.append(float(tel["wall_fps"]))

            s_m = tel.get("s_m")
            if pending_verify is not None:
                expect_p = pending_verify["preset"]
                expect_n = pending_verify["expect_night"]
                preset_ok = (w_cur.get("preset") == expect_p)
                lights_ok = (not expect_n) or (bool(w_cur.get("is_night")) and bool(w_cur.get("lights_on")))
                if preset_ok and lights_ok:
                    pending_verify["verified"] = True
                    pending_verify["applied_sim_t"] = tel.get("sim_time_s")
                    pending_verify["applied_s_m"] = s_m
                    pending_verify["is_night"] = bool(w_cur.get("is_night"))
                    pending_verify["lights_on"] = bool(w_cur.get("lights_on"))
                    pending_verify["ctl_fps"] = tel.get("ctl_fps")
                    print(f"  [WEATHER_STRESS] verified: {json.dumps(pending_verify)}", flush=True)
                    pending_verify = None

            if pending_verify is None and applied_idx < len(sched) and s_m is not None:
                trig_s, preset, expect_night = sched[applied_idx]
                if float(s_m) >= float(trig_s):
                    payload = {"preset": preset, "auto_night_lights": True}
                    pcode, _ = _http_json(f"{base_url}/api/env/weather", payload=payload, timeout=5.0)
                    rec = dict(
                        trigger_s_m=float(trig_s),
                        preset=preset,
                        expect_night=bool(expect_night),
                        post_code=int(pcode),
                        posted=(pcode in (200, 202)),
                        posted_s_m=float(s_m),
                        posted_sim_t=tel.get("sim_time_s"),
                        verified=False,
                    )
                    transitions.append(rec)
                    pending_verify = rec
                    applied_idx += 1
                    print(f"  [WEATHER_STRESS] triggered s={s_m:.1f}m -> {preset} (http {pcode})", flush=True)

            time.sleep(0.4)

        proc.wait(timeout=30)
        drain_th.join(timeout=5.0)
        out_txt = "".join(out_chunks)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        stray_after = cleanup_carla_world()

    wall_s = round(time.time() - t_start, 1)
    after = set(glob.glob(os.path.join(out_dir, "carla_*.json")))
    new_files = sorted(after - before)
    if not new_files:
        raise RuntimeError(
            f"Weather transition carla_run exited with rc={proc.returncode} without report JSON:\n{out_txt[-1200:]}"
        )
    with open(new_files[-1], encoding="utf-8") as f:
        data = json.load(f)
    res = _score_result(data["results"][0])
    res["wall_time_s"] = wall_s
    res["raw_json"] = os.path.basename(new_files[-1])
    res["stray_after_cleanup"] = int(stray_after)
    res["carla_run_rc"] = int(proc.returncode)

    csv_p = os.path.join(res.get("dump") or "", "frames.csv")
    spike_diag = analyze_weather_transition_frames(csv_p, transitions)

    all_trans_ok = (len(transitions) == len(sched)) and all(t_.get("verified") for t_ in transitions)
    night_lights_ok = all(
        (not t_.get("expect_night")) or (t_.get("is_night") and t_.get("lights_on"))
        for t_ in transitions
    )
    mean_fps = float(res.get("ctl_fps_mean") or 0.0)
    min_fps_sample = round(float(min(fps_samples)), 1) if fps_samples else mean_fps
    p05_fps_sample = round(float(np.percentile(fps_samples, 5)), 1) if fps_samples else mean_fps
    stable_fps = (mean_fps >= 17.5) and (min_fps_sample >= 14.0)
    zero_crash = (proc.returncode == 0) and (not live_errors) and (res.get("aborted") is None)
    full_comp = bool((res.get("fsd_v2_strict") or {}).get("strict_pass"))
    zero_spike = bool(spike_diag.get("zero_steering_spike", False))

    checks = dict(
        all_transitions_applied=all_trans_ok,
        night_lights_verified=night_lights_ok,
        zero_crash=zero_crash,
        full_completion_strict_pass=full_comp,
        zero_steering_spike=zero_spike,
        stable_fps=stable_fps,
        zero_stray_actors=(stray_after == 0),
    )
    passed = all(checks.values())

    summary = dict(
        passed=passed,
        checks=checks,
        schedule=[dict(s_m=s_, preset=p_, expect_night=n_) for s_, p_, n_ in sched],
        transitions=transitions,
        steering_spike_analysis=spike_diag,
        fps_telemetry=dict(
            samples=len(fps_samples),
            mean_ctl_fps=mean_fps,
            min_sample_ctl_fps=min_fps_sample,
            p05_sample_ctl_fps=p05_fps_sample,
            mean_wall_fps=round(float(np.mean(wall_fps_samples)), 1) if wall_fps_samples else None,
        ),
        live_errors=live_errors,
        stray_after_cleanup=int(stray_after),
        result=res,
    )
    print(
        f"  [WEATHER_STRESS] DONE passed={passed} FSD={res['fsd_score'].get('total_100')} "
        f"STRICT={res['fsd_v2_strict'].get('total_100')}({res['fsd_v2_strict'].get('strict_pass')}) "
        f"checks={checks}",
        flush=True,
    )
    return summary


def format_stress_md(tag: str, multiseed: dict | None = None, weather_transition: dict | None = None) -> str:
    lines = [f"# ROAD FSD Track D Stress Benchmark ({tag})", ""]

    if weather_transition is not None:
        r = weather_transition.get("result") or {}
        st = r.get("fsd_v2_strict") or {}
        sc = r.get("fsd_score") or {}
        sp = weather_transition.get("steering_spike_analysis") or {}
        fps = weather_transition.get("fps_telemetry") or {}
        chk = weather_transition.get("checks") or {}
        lines += [
            "## 1. Mid-Drive Live Weather Transition 1-Lap Stress Test",
            "",
            f"- **Overall**: **{'PASS' if weather_transition.get('passed') else 'FAIL'}**",
            f"- **Score**: FSD **{sc.get('total_100', 0):.1f}/100**, `fsd_v2_strict` **{st.get('total_100', 0):.1f}/100** (`strict_pass={st.get('strict_pass')}`)",
            f"- **Safety**: complete=`{int(bool(r.get('route_complete')))}`, coll=`{int(bool(r.get('collision')))}`, "
            f"static=`{len(r.get('static_contact') or [])}`, tl_red=`{r.get('tl_red_stops')}/{r.get('tl_red_runs')}`, "
            f"stops=`{r.get('stops_ok')}/9`, stray=`{weather_transition.get('stray_after_cleanup')}`",
            f"- **Steering Stability**: `max_1tick_jump={sp.get('max_1tick_steer_jump_rad')} rad`, "
            f"`max_steer_rate={sp.get('max_steer_rate_rads')} rad/s`, `zero_steering_spike={sp.get('zero_steering_spike')}`",
            f"- **CPU FPS**: mean `{fps.get('mean_ctl_fps')} FPS`, p05 `{fps.get('p05_sample_ctl_fps')} FPS`, min `{fps.get('min_sample_ctl_fps')} FPS`",
            f"- **Gate Checks**: `{json.dumps(chk)}`",
            "",
            "| trigger s (m) | preset | applied s (m) | night / lights | verified | max 1-tick dSteer (rad) | max lat (m) | spike |",
            "|---|---|---|---|---|---|---|---|",
        ]
        sp_map = {
            (x.get("trigger_s_m"), x.get("preset")): x
            for x in (sp.get("per_transition") or [])
        }
        for tr in weather_transition.get("transitions") or []:
            sd = sp_map.get((tr.get("trigger_s_m"), tr.get("preset")), {})
            lines.append(
                f"| {tr.get('trigger_s_m')} | {tr.get('preset')} | {tr.get('applied_s_m', '-')} | "
                f"{tr.get('is_night')}/{tr.get('lights_on')} | {tr.get('verified')} | "
                f"{sd.get('max_1tick_steer_jump_rad', '-')} | {sd.get('max_abs_lat_m', '-')} | {sd.get('spike_detected', False)} |"
            )
        lines.append("")

    if multiseed is not None:
        runs = multiseed.get("runs") or []
        agg = multiseed.get("summary") or {}
        ov = agg.get("overall") or {}
        cfg = multiseed.get("config") or {}
        lines += [
            "## 2. Multi-Seed + Random Dynamic NPC Stress Matrix",
            "",
            f"> Config: weathers=`{cfg.get('weathers')}`, seeds=`{cfg.get('seeds')}`, "
            f"NPC vehicles=`{cfg.get('npc_vehicles')}`, NPC walkers=`{cfg.get('npc_walkers')}`",
            "",
            f"- **Strict Pass Rate**: **{ov.get('strict_pass', 0)}/{ov.get('runs', 0)}** ({100.0 * ov.get('strict_pass_rate', 0.0):.1f}%) | "
            f"**Safety Pass Rate** (complete + 0 coll + 0 red): **{ov.get('safety_pass', 0)}/{ov.get('runs', 0)}** ({100.0 * ov.get('safety_pass_rate', 0.0):.1f}%)",
            f"- **`fsd_v2_strict`**: mean **{ov.get('mean_fsd_v2_strict', 0):.2f}**, min **{ov.get('min_fsd_v2_strict', 0):.2f}**, max **{ov.get('max_fsd_v2_strict', 0):.2f}**",
            f"- **Safety Totals**: collisions=`{ov.get('collisions', 0)}`, static=`{ov.get('static_contacts', 0)}`, "
            f"red_stops=`{ov.get('tl_red_stops', 0)}`, red_runs=`{ov.get('tl_red_runs', 0)}`, tl_false=`{ov.get('tl_false_stops', 0)}`",
            f"- **Korean RTOR**: legal RTOR=`{ov.get('tl_rtor_ok', 0)}`, `HOLD_CROSS_VEH` yields=`{ov.get('rtor_cross_veh_holds', 0)}`",
            f"- **Lateral & FPS**: mean_lat=`{ov.get('mean_lat_err_m')}m`, worst p95_lat=`{ov.get('max_p95_lat_err_m')}m`, "
            f"mean FPS=`{ov.get('mean_ctl_fps')}` (min `{ov.get('min_ctl_fps')}`)",
            "",
            "### Per-Weather Summary",
            "",
            "| weather | strict pass | safety pass | mean/min fsd_v2_strict | coll/stat | tl_red (S/R) | RTOR / HOLD_CROSS_VEH | mean lat / max p95 | mean FPS |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for w, stw in (agg.get("by_weather") or {}).items():
            lines.append(
                f"| {w} | {stw.get('strict_pass')}/{stw.get('runs')} | {stw.get('safety_pass')}/{stw.get('runs')} | "
                f"**{stw.get('mean_fsd_v2_strict')}** / {stw.get('min_fsd_v2_strict')} | "
                f"{stw.get('collisions')}/{stw.get('static_contacts')} | {stw.get('tl_red_stops')}/{stw.get('tl_red_runs')} | "
                f"{stw.get('tl_rtor_ok')} / {stw.get('rtor_cross_veh_holds')} | "
                f"{stw.get('mean_lat_err_m')} / {stw.get('max_p95_lat_err_m')} | {stw.get('mean_ctl_fps')} |"
            )

        lines += [
            "",
            "### Per-Run Breakdown",
            "",
            "| weather | seed | FSD | fsd_v2_strict | compl | coll/stat | tl_red (S/R) | RTOR (ok/xveh) | stops<=2m (MAE) | scen | mean/p95 lat | FPS | wall s |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for item in runs:
            r = item["result"]
            sc = r.get("fsd_score") or {}
            st = r.get("fsd_v2_strict") or {}
            cf = r.get("fsd_comfort") or {}
            r9 = r.get("route9_scenarios") or {}
            sp_txt = "PASS" if st.get("strict_pass") else "FAIL"
            mae = cf.get("stops_mae_m")
            mae_txt = f"{mae:.2f}m" if mae is not None else "-"
            lines.append(
                f"| {item['weather']} | {item['seed']} | {sc.get('total_100', 0):.1f} | "
                f"**{st.get('total_100', 0):.1f} ({sp_txt})** | {int(bool(r.get('route_complete')))} | "
                f"{int(bool(r.get('collision')))}/{len(r.get('static_contact') or [])} | "
                f"{r.get('tl_red_stops', '-')}/{r.get('tl_red_runs', '-')} | "
                f"{r.get('tl_rtor_ok', 0)}/{_extract_rtor_cross_veh_holds(r)} | "
                f"{r.get('stops_ok', 0)}/9 ({mae_txt}) | {r9.get('passed', 0)}/{r9.get('total', 9)} | "
                f"{r.get('mean_lat_err_m', '-')}/{r.get('p95_lat_err_m', '-')} | "
                f"{r.get('ctl_fps_mean', '-')} | {r.get('wall_time_s', '-')} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def save_stress_report(out_dir: str, tag: str, opts: list[str], multiseed: dict | None, weather_transition: dict | None):
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, f"bench_stress_{tag}.json")
    mp = os.path.join(out_dir, f"bench_stress_{tag}.md")
    payload = dict(
        tag=tag,
        opts=opts,
        timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
        weather_transition=weather_transition,
        multiseed=multiseed,
    )
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    md = format_stress_md(tag, multiseed=multiseed, weather_transition=weather_transition)
    with open(mp, "w", encoding="utf-8") as f:
        f.write(md)
    return jp, mp


def main():
    ap = argparse.ArgumentParser(description="ROAD FSD Track D Multi-Seed + Random NPC + Weather-Transition Stress Runner")
    ap.add_argument("--mode", choices=["multiseed", "weather_transition", "all"], default="all")
    ap.add_argument("--tag", default="v16_stress")
    ap.add_argument("--weathers", default=",".join(CORE_WEATHERS), help="Comma-separated weather presets for multiseed")
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS), help="Comma-separated integer seeds")
    ap.add_argument("--npc_vehicles", type=int, default=DEFAULT_NPC_VEHICLES)
    ap.add_argument("--npc_walkers", type=int, default=DEFAULT_NPC_WALKERS)
    ap.add_argument("--wt_npc_vehicles", type=int, default=0, help="Optional NPC vehicles during weather_transition lap")
    ap.add_argument("--wt_npc_walkers", type=int, default=0, help="Optional NPC walkers during weather_transition lap")
    ap.add_argument("--live_control_port", type=int, default=8767)
    ap.add_argument("--dump", type=int, default=200)
    ap.add_argument("--stop_det", default="onnx", choices=["none", "cv", "onnx", "onnx_front"])
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "carla"))
    a = ap.parse_args()

    opts = a.opt or ["preset=hybrid_c_active"]
    weathers = [w.strip() for w in a.weathers.split(",") if w.strip()]
    seeds = [int(s.strip()) for s in a.seeds.split(",") if s.strip()]

    weather_transition = None
    multiseed = None

    if a.mode in ("weather_transition", "all"):
        print("=== TRACK D: Mid-Drive Live Weather Transition 1-Lap Stress Test ===", flush=True)
        weather_transition = run_weather_transition_stress(
            sys.executable,
            a.out,
            opts,
            port=a.live_control_port,
            dump_n=a.dump,
            stop_det=a.stop_det,
            npc_vehicles=a.wt_npc_vehicles,
            npc_walkers=a.wt_npc_walkers,
        )
        jp, mp = save_stress_report(a.out, a.tag, opts, multiseed, weather_transition)
        print("STRESS_SAVED", jp, mp, flush=True)

    if a.mode in ("multiseed", "all"):
        runs = []
        cfg = dict(
            weathers=weathers,
            seeds=seeds,
            npc_vehicles=int(a.npc_vehicles),
            npc_walkers=int(a.npc_walkers),
        )
        total = len(weathers) * len(seeds)
        idx = 0
        for w in weathers:
            for sd in seeds:
                idx += 1
                print(
                    f"=== TRACK D MULTISEED [{idx}/{total}] weather={w} seed={sd} "
                    f"npc={a.npc_vehicles}/{a.npc_walkers} ===",
                    flush=True,
                )
                res = run_stress_lap(
                    sys.executable,
                    a.out,
                    opts,
                    weather=w,
                    seed=sd,
                    npc_vehicles=a.npc_vehicles,
                    npc_walkers=a.npc_walkers,
                    dump_n=a.dump,
                    real_signals=True,
                    stop_det=a.stop_det,
                )
                runs.append(dict(weather=w, seed=sd, result=res))
                multiseed = dict(config=cfg, runs=runs, summary=summarize_multiseed(runs))
                jp, mp = save_stress_report(a.out, a.tag, opts, multiseed, weather_transition)
                st = res.get("fsd_v2_strict") or {}
                print(
                    f"  DONE [{w} s={sd}] STRICT={st.get('total_100')}({st.get('strict_pass')}) "
                    f"coll={res.get('collision')} tl={res.get('tl_red_stops')}/{res.get('tl_red_runs')} "
                    f"rtor={res.get('tl_rtor_ok')}/xveh={res.get('rtor_cross_veh_holds')} "
                    f"fps={res.get('ctl_fps_mean')} -> {jp}",
                    flush=True,
                )

    jp, mp = save_stress_report(a.out, a.tag, opts, multiseed, weather_transition)
    print(format_stress_md(a.tag, multiseed=multiseed, weather_transition=weather_transition), flush=True)
    print("TRACK_D_STRESS_COMPLETE", jp, mp, flush=True)


if __name__ == "__main__":
    main()
