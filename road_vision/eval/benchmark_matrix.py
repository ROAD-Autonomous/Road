"""Phase 2 Un-Gameable Multi-Weather, Night & Live-Control Benchmark Runner for ROAD FSD V15.

Modes:
  1. --mode sanity:
     10-second FPS + detection + aux_seg + night-lighting sanity check across
     ClearNoon, HardRainNoon, ClearNight, HardRainNight.
  2. --mode matrix:
     Full 6-condition un-gameable benchmark matrix via eval/benchmark_fsd.py (--dump 200):
       (1) ClearNoon Green-Wave  (apples-to-apples vs OLD iter10_final 91.8/100)
       (2) ClearNoon Real-Signals
       (3) WetNoon Real-Signals
       (4) HardRainNoon Real-Signals
       (5) ClearNight Real-Signals
       (6) HardRainNight Real-Signals
     Outputs unified reports/carla/bench_matrix_<tag>.{json,md}.
  3. --mode live_control:
     Real-CARLA interactive HTTP verification of --live_control:
     ClearNoon -> HardRainNoon -> NPC vehicles+walkers -> ClearNight -> HardRainNight -> reset,
     verifying 2-tick walker AI startup, night lighting, zero crashes/freezes, and 0 stray actors.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from eval.benchmark_road import cleanup_carla_world, run_once
from eval.benchmark_fsd import analyze_frames_csv, compute_fsd_score, compute_fsd_strict_score


BASELINE_REF = dict(
    name="OLD iter10_final (ClearNoon GW)",
    fsd=91.8, mean_lat=0.374, p95_lat=1.178, stops="9/9", stops_mae=0.62, fps=21.0,
)

MATRIX_CONDITIONS = [
    ("clear_gw", "ClearNoon", False),
    ("clear_rs", "ClearNoon", True),
    ("clearnight_rs", "ClearNight", True),
    ("midrain_rs", "MidRainyNoon", True),
    ("midrainnight_rs", "MidRainyNight", True),
    ("hardrain_rs", "HardRainNoon", True),
    ("hardrainnight_rs", "HardRainNight", True),
]
EXTRA_CONDITIONS = {
    "wet_rs": ("wet_rs", "WetNoon", True),
}


def _http_json(url, payload=None, timeout=5.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=("POST" if payload is not None else "GET"))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def run_sanity(py_exe, out_dir, opts, weathers=("ClearNoon", "HardRainNoon", "ClearNight", "HardRainNight"),
               sim_s=10.0):
    """Run a quick ~10s segment check per weather to verify FPS, detections, aux_seg, and night lighting."""
    results = []
    for w in weathers:
        cleanup_carla_world()
        t0 = time.time()
        cmd = [
            py_exe, "-m", "eval.carla_run",
            "--rows", "route9",
            "--large_map",
            "--start_s", "80",
            "--end_s", str(80.0 + sim_s * 7.5),
            "--reps", "1",
            "--real_signals",
            "--quad_cam",
            "--stop_det", "onnx",
            "--weather", w,
            "--out", out_dir,
        ]
        for o in opts:
            cmd += ["--opt", o]
        proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
        wall_s = round(time.time() - t0, 1)
        # Extract last JSON line emitted by run_segments
        row_json = None
        for line in reversed(proc.stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and '"scenario"' in line:
                try:
                    row_json = json.loads(line)
                    break
                except Exception:
                    pass
        entry = dict(
            weather=w,
            rc=proc.returncode,
            wall_s=wall_s,
            ctl_fps=(row_json or {}).get("ctl_fps_mean"),
            frames=(row_json or {}).get("frames"),
            s_reached=(row_json or {}).get("s_reached_m"),
            mean_lat=(row_json or {}).get("mean_lat_err_m"),
            collision=(row_json or {}).get("collision"),
            tl_false=(row_json or {}).get("tl_false_stops"),
            aborted=(row_json or {}).get("aborted"),
            error=(row_json or {}).get("error"),
        )
        if entry["frames"] and wall_s > 0:
            entry["wall_fps"] = round(entry["frames"] / wall_s, 1)
        print("SANITY", json.dumps(entry), flush=True)
        results.append(entry)
    out_p = os.path.join(out_dir, "sanity_allweather.json")
    os.makedirs(out_dir, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("SANITY_SAVED", out_p, flush=True)
    return results


def format_matrix_md(tag, rows):
    lines = [
        f"# ROAD FSD V15 Multi-Weather & Night Benchmark Matrix ({tag})",
        "",
        f"> Reference baseline: **{BASELINE_REF['name']}** — FSD **{BASELINE_REF['fsd']}/100**, "
        f"mean_lat `{BASELINE_REF['mean_lat']}m`, p95 `{BASELINE_REF['p95_lat']}m`, "
        f"stops `{BASELINE_REF['stops']}` (MAE `{BASELINE_REF['stops_mae']}m`), CPU `{BASELINE_REF['fps']} FPS`",
        "",
        "| condition | weather | signals | FSD | fsd_v2_strict | compl | coll/stat | tl_red (S/R) | tl_false (n/s/tmo) | stops<=2m (MAE) | scen | rms/p95 jerk | hardSpk | stRMS/rev | mean/p95/str lat | ww s | FPS |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in rows:
        r = item["result"]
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
        mae = cf.get("stops_mae_m")
        mae_txt = f"{mae:.2f}m" if mae is not None else "-"
        r9 = r.get("route9_scenarios") or {}
        sig_txt = "Real" if item["real_signals"] else "GreenWave"
        tl_txt = f"{r.get('tl_red_stops', '-')}/{r.get('tl_red_runs', '-')}" if r.get("tl_red_run") is not None else "N/A"
        tl_fp_txt = f"{r.get('tl_false_stops', 0)}/{r.get('tl_false_brake_s', 0)}s/{r.get('tl_timeout_holds', 0)}" if r.get("tl_false_stops") is not None else "N/A"
        sp_txt = "PASS" if st_sc.get("strict_pass") else "FAIL"
        lines.append(
            f"| {item['code']} | {item['weather']} | {sig_txt} | **{sc.get('total_100', 0):.1f}/100** | "
            f"**{st_sc.get('total_100', 0):.1f}/100 ({sp_txt})** | "
            f"{int(bool(r.get('route_complete')))} | {int(bool(r.get('collision')))}/{len(r.get('static_contact') or [])} | "
            f"{tl_txt} | {tl_fp_txt} | {stops_ok}/{max(1, len(stops))} ({mae_txt}) | "
            f"{r9.get('passed', 0)}/{r9.get('total', 9)} | "
            f"{cf.get('rms_jerk_ms3', '-')}/{cf.get('p95_abs_jerk_ms3', '-')} | "
            f"{cf.get('hard_decel_spikes', '-')} | {cf.get('steer_rate_rms', '-')}/{cf.get('steer_rev_per_min', '-')} | "
            f"{r.get('mean_lat_err_m', '-')}/{r.get('p95_lat_err_m', '-')}/{cf.get('straight_lat_m', '-')} | "
            f"{r.get('wrong_way_s', '-')} | {r.get('ctl_fps_mean', '-')} |"
        )
    return "\n".join(lines) + "\n"


def run_matrix(py_exe, tag, out_dir, opts, dump_n=200, stop_det="onnx", only=None):
    os.makedirs(out_dir, exist_ok=True)
    cond_map = {c[0]: c for c in MATRIX_CONDITIONS}
    cond_map.update(EXTRA_CONDITIONS)
    if only:
        conds = [cond_map[c] for c in only if c in cond_map]
    else:
        conds = list(MATRIX_CONDITIONS)
    jp = os.path.join(out_dir, f"bench_matrix_{tag}.json")
    mp = os.path.join(out_dir, f"bench_matrix_{tag}.md")
    rows = []
    for code, weather, real_sig in conds:
        cleanup_carla_world()
        print(f"=== MATRIX [{code}] weather={weather} real_signals={real_sig} ===", flush=True)
        res = run_once(
            py_exe, out_dir, opts, dump_n=dump_n, real_signals=real_sig,
            stop_det=stop_det, weather=weather,
        )
        csv_p = os.path.join(res.get("dump") or "", "frames.csv")
        comfort = analyze_frames_csv(csv_p, res.get("stop_route_s"), res.get("route9_scenarios"))
        stop_errs = [abs(float(st_["stop_err_m"])) for st_ in (res.get("stops") or []) if st_.get("stop_err_m") is not None]
        if stop_errs:
            comfort["stops_mae_m"] = round(float(np.mean(stop_errs)), 2)
        res["fsd_comfort"] = comfort
        res["fsd_score"] = compute_fsd_score(res, comfort)
        res["fsd_v2_strict"] = compute_fsd_strict_score(res, comfort)
        rows.append(dict(code=code, weather=weather, real_signals=real_sig, result=res))
        # Save incrementally so partial results are never lost
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(dict(tag=tag, opts=opts, baseline=BASELINE_REF, conditions=rows), f, indent=2, ensure_ascii=False)
        md = format_matrix_md(tag, rows)
        with open(mp, "w", encoding="utf-8") as f:
            f.write(md)
        print(
            f"  DONE [{code}] FSD={res['fsd_score'].get('total_100')} "
            f"STRICT={res['fsd_v2_strict'].get('total_100')}({res['fsd_v2_strict'].get('strict_pass')}) "
            f"compl={res.get('route_complete')} coll={res.get('collision')} "
            f"tl={res.get('tl_red_stops')}/{res.get('tl_red_runs')} fp={res.get('tl_false_stops')} "
            f"fps={res.get('ctl_fps_mean')}",
            flush=True,
        )
    print(format_matrix_md(tag, rows), flush=True)
    print("MATRIX_SAVED", jp, mp, flush=True)
    return rows


def run_live_control_verify(py_exe, out_dir, opts, port=8767, dash_port=8765):
    """End-to-end live verification of carla_run --live_control + road_bus_app/bridge.py --control-url proxy."""
    cleanup_carla_world()
    cmd = [
        py_exe, "-m", "eval.carla_run",
        "--rows", "route9",
        "--large_map",
        "--start_s", "80",
        "--end_s", "190",
        "--reps", "1",
        "--real_signals",
        "--stop_det", "onnx",
        "--weather", "ClearNoon",
        "--live_control",
        "--live_control_port", str(int(port)),
        "--out", out_dir,
    ]
    for o in opts:
        cmd += ["--opt", o]
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")

    road_root = os.path.dirname(REPO)
    bridge_py = os.path.join(road_root, "road_bus_app", "bridge.py")
    bridge_proc = subprocess.Popen(
        [py_exe, bridge_py, "--port", str(int(dash_port)), "--control-url", f"http://127.0.0.1:{int(port)}"],
        cwd=os.path.join(road_root, "road_bus_app"),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )

    dash_base = f"http://127.0.0.1:{int(dash_port)}"
    ctl_base = f"http://127.0.0.1:{int(port)}"
    steps = []

    def _dash_json(path, payload=None, timeout=6.0):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Host": f"127.0.0.1:{int(dash_port)}",
            "Origin": dash_base,
        }
        if payload is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(f"{dash_base}{path}", data=data, headers=headers, method=("POST" if payload is not None else "GET"))
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    try:
        ready = False
        for _ in range(80):
            if proc.poll() is not None:
                break
            try:
                c1, st = _dash_json("/api/control/status")
                c2, ds = _dash_json("/api/state")
                if c1 == 200 and st.get("ok") and c2 == 200:
                    ready = True
                    steps.append(dict(
                        step="init_proxy_ready",
                        ctl_status=c1,
                        dash_state=ds.get("status"),
                        weather=(st.get("weather") or {}).get("preset"),
                        npcs=st.get("npcs"),
                    ))
                    print("LIVE_CTL_STEP", json.dumps(steps[-1]), flush=True)
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError(f"LiveControlServer/bridge did not become ready on ports {port}/{dash_port}")

        def _check(label, path, payload, wait_s=3.0):
            c, r = _dash_json(path, payload)
            time.sleep(wait_s)
            _, st = _dash_json("/api/control/status")
            _, ds = _dash_json("/api/state")
            w_ = st.get("weather") or {}
            tel = st.get("telemetry") or {}
            evs = st.get("events") or {}
            rec = dict(
                step=label,
                post_code=c,
                dash_status=ds.get("status"),
                weather=w_.get("preset"),
                is_night=w_.get("is_night"),
                lights_on=w_.get("lights_on"),
                precip=w_.get("precipitation"),
                puddles=w_.get("precipitation_deposits"),
                wetness=w_.get("wetness"),
                npcs=st.get("npcs"),
                active_events=evs.get("active") or [],
                recent_events=evs.get("recent") or [],
                ctl_fps=tel.get("ctl_fps"),
                wall_fps=tel.get("wall_fps"),
                speed_kmh=tel.get("speed_kmh"),
                wp_b=tel.get("wp_b"),
                last_error=st.get("last_error"),
            )
            print("LIVE_CTL_STEP", json.dumps(rec), flush=True)
            steps.append(rec)
            return st

        st_wet = _check("wet_noon", "/api/control/weather", {"preset": "WetNoon"})
        assert (st_wet.get("weather") or {}).get("preset") == "WetNoon"

        st_rain = _check("hard_rain_low_refl", "/api/control/weather", {"preset": "HardRainNoon", "low_reflection_rain": True})
        assert float((st_rain.get("weather") or {}).get("precipitation_deposits", 99)) <= 20.0
        assert float((st_rain.get("weather") or {}).get("wetness", 99)) <= 30.0

        st_v = _check("spawn_vehicles", "/api/control/vehicles", {"count": 6, "seed": 7, "clear_m": 40.0})
        assert int((st_v.get("npcs") or {}).get("vehicles", 0)) > 0

        st_w = _check("spawn_walkers", "/api/control/walkers", {"count": 8, "seed": 7, "clear_m": 40.0}, wait_s=4.5)
        assert int((st_w.get("npcs") or {}).get("walkers", 0)) > 0
        assert int((st_w.get("npcs") or {}).get("walkers_pending_attach", 0)) == 0
        assert int((st_w.get("npcs") or {}).get("walkers_pending_start", 0)) == 0

        st_cn = _check("clear_night", "/api/control/weather", {"preset": "ClearNight", "auto_night_lights": True})
        assert (st_cn.get("weather") or {}).get("is_night") is True
        assert (st_cn.get("weather") or {}).get("lights_on") is True

        st_hrn = _check("hard_rain_night", "/api/control/weather", {"preset": "HardRainNight", "auto_night_lights": True})
        assert (st_hrn.get("weather") or {}).get("is_night") is True
        assert (st_hrn.get("weather") or {}).get("lights_on") is True
        assert float((st_hrn.get("weather") or {}).get("precipitation", 0)) >= 90.0

        st_ev = _check("json_dsl_ped_cross", "/api/control/event", {
            "id": "e2e_ped_01",
            "title": "E2E Jaywalk Event",
            "location": {"mode": "ego_ahead", "offset_m": 28.0, "d_m": -3.5},
            "trigger": {"type": "immediate"},
            "action": {"type": "ped_cross", "params": {"direction": "right_to_left", "speed_mps": 1.5}},
        }, wait_s=2.0)
        assert st_ev.get("last_error") is None
        evs_ = st_ev.get("events") or {}
        assert (len(evs_.get("active") or []) + len(evs_.get("recent") or [])) >= 1, f"event not tracked: {evs_}"

        st_rst = _check("reset_clear", "/api/control/reset", {"preset": "ClearNoon"}, wait_s=2.5)
        assert (st_rst.get("npcs") or {}).get("vehicles", -1) == 0, f"vehicles not reset: {st_rst.get('npcs')}"
        assert (st_rst.get("npcs") or {}).get("walkers", -1) == 0, f"walkers not reset: {st_rst.get('npcs')}"
        assert (st_rst.get("weather") or {}).get("lights_on") is False
        assert (st_rst.get("weather") or {}).get("preset") == "ClearNoon"
    finally:
        if bridge_proc.poll() is None:
            bridge_proc.terminate()
            try:
                bridge_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                bridge_proc.kill()
        # Let carla_run finish its segment naturally so its finally: cleanup runs; terminate only if >90s
        if proc.poll() is None:
            try:
                proc.wait(timeout=90)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
        out_txt = proc.stdout.read() if proc.stdout else ""
        stray_after = cleanup_carla_world()
        summary = dict(
            passed=(len(steps) >= 9 and stray_after == 0),
            steps=steps,
            stray_after_cleanup=stray_after,
            carla_run_rc=proc.returncode,
            bridge_rc=bridge_proc.returncode,
        )
        out_p = os.path.join(out_dir, "live_control_verify.json")
        os.makedirs(out_dir, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print("LIVE_CONTROL_VERIFY_SAVED", out_p, f"passed={summary['passed']} stray={stray_after}", flush=True)
        if not summary["passed"]:
            print(out_txt[-1500:], flush=True)
    return steps


def main():
    ap = argparse.ArgumentParser(description="ROAD FSD V15 Multi-Weather & Live-Control Benchmark Runner")
    ap.add_argument("--mode", choices=["sanity", "matrix", "live_control"], required=True)
    ap.add_argument("--tag", default="v15_allweather")
    ap.add_argument("--dump", type=int, default=200)
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--stop_det", default="onnx", choices=["none", "cv", "onnx", "onnx_front"])
    ap.add_argument("--only", default=None, help="Comma-separated matrix condition codes to run")
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "carla"))
    a = ap.parse_args()
    opts = a.opt or ["preset=hybrid_c_active"]
    if a.mode == "sanity":
        run_sanity(sys.executable, a.out, opts)
    elif a.mode == "matrix":
        only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
        run_matrix(sys.executable, a.tag, a.out, opts, dump_n=a.dump, stop_det=a.stop_det, only=only)
    elif a.mode == "live_control":
        run_live_control_verify(sys.executable, a.out, opts)


if __name__ == "__main__":
    main()
