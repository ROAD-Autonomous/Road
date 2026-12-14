"""Strict GT Benchmark Runner for ROAD Vision Autonomous Bus.
Runs route9 (--large_map --route9_scen9 --strict_gt --quad_cam) N times and outputs a clear
anti-gaming scorecard JSON + Markdown report under reports/carla/bench_<tag>.{json,md}."""
import argparse
import glob
import json
import os
import subprocess
import sys
import time


REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cleanup_carla_world(host="127.0.0.1", port=2000):
    """Remove any stray vehicles, walkers, sensors, or bus-stop props and reset synchronous mode."""
    import carla
    client = carla.Client(host, int(port))
    client.set_timeout(10.0)
    world = client.get_world()
    settings = world.get_settings()
    if settings.synchronous_mode:
        world.tick()
    stray = [
        a for a in world.get_actors()
        if a.type_id.startswith(("vehicle.", "walker.", "sensor.")) or "busstop" in a.type_id
    ]
    if stray:
        stray_sorted = sorted(stray, key=lambda a: 0 if a.type_id.startswith("sensor.") else 1)
        for a in stray_sorted:
            if hasattr(a, "stop"):
                try:
                    a.stop()
                except Exception:
                    pass
        client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in stray_sorted], True)
        if settings.synchronous_mode:
            world.tick()
    settings = world.get_settings()
    if settings.synchronous_mode or settings.fixed_delta_seconds is not None:
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
    # Restore native CARLA Town10HD traffic light phase timings & reset timers cleanly
    for tl in world.get_actors().filter("traffic.traffic_light"):
        try:
            tl.freeze(False)
            tl.set_green_time(10.0)
            tl.set_yellow_time(3.0)
            tl.set_red_time(2.0)
        except Exception:
            pass
    try:
        world.reset_all_traffic_lights()
    except Exception:
        pass
    try:
        world.set_weather(carla.WeatherParameters.ClearNoon)
    except Exception:
        pass
    try:
        lm = world.get_lightmanager()
        lm.turn_off(lm.get_all_lights(carla.LightGroup.Street))
        time.sleep(0.25)
    except Exception:
        pass
    return len(stray)


def run_once(py_exe, out_dir, opts, dump_n=0, real_signals=True, stop_det="onnx",
             weather=None, npc_vehicles=0, npc_walkers=0, laps=1, stop_hint_noise=0.0):
    os.makedirs(out_dir, exist_ok=True)
    before = set(glob.glob(os.path.join(out_dir, "carla_*.json")))
    cmd = [
        py_exe, "-m", "eval.carla_run",
        "--rows", "route9",
        "--large_map",
        "--route9_scen9",
        "--strict_gt",
        "--quad_cam",
        "--out", out_dir,
    ]
    if real_signals:
        cmd.append("--real_signals")
    if stop_det and stop_det != "none":
        cmd += ["--stop_det", stop_det]
    if weather:
        cmd += ["--weather", str(weather)]
    if int(npc_vehicles or 0) > 0:
        cmd += ["--npc_vehicles", str(int(npc_vehicles))]
    if int(npc_walkers or 0) > 0:
        cmd += ["--npc_walkers", str(int(npc_walkers))]
    if int(laps or 1) > 1:
        cmd += ["--laps", str(int(laps))]
    if float(stop_hint_noise or 0.0) > 0.0:
        cmd += ["--stop_hint_noise", str(float(stop_hint_noise))]
    if dump_n > 0:
        cmd += ["--dump", str(dump_n)]
    for o in opts:
        cmd += ["--opt", o]
    if not real_signals:
        cmd += ["--opt", "tlight=false"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=REPO, text=True, encoding="utf-8", errors="replace")
    elapsed = round(time.time() - t0, 1)
    after = set(glob.glob(os.path.join(out_dir, "carla_*.json")))
    new_files = sorted(after - before)
    if not new_files:
        raise RuntimeError(f"carla_run exited with {proc.returncode} without writing a report JSON")
    data = json.load(open(new_files[-1], encoding="utf-8"))
    res = data["results"][0]
    res["wall_time_s"] = elapsed
    return res


def format_md(tag, reps_res):
    lines = [
        f"# ROAD Strict GT Benchmark ({tag})",
        "",
        "| rep | complete | s_reached / 1868 m | stops (<=2m) | stops_vis | scen PASS | mean lat | p95 lat | wrong-way s | coll | static | tl_red | FPS | aborted |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(reps_res, 1):
        stops = r.get("stops") or []
        stops_ok = sum(
            1 for s in stops
            if not s.get("skipped") and not s.get("incomplete")
            and s.get("stop_err_m") is not None and abs(float(s["stop_err_m"])) <= 2.0
            and abs(float(s.get("stop_gt_lat_m", 0.0))) <= 1.75
        )
        stops_vis = sum(1 for s in stops if s.get("vision"))
        sc = r.get("route9_scenarios") or {}
        sc_pass = f"{sc.get('passed', 0)}/{sc.get('total', 9)}"
        sc_n = len(r.get("static_contact") or [])
        tl_r = r.get("tl_red_run")
        lines.append(
            f"| {i} | {int(bool(r.get('route_complete')))} | {r.get('s_reached_m', '-')} | "
            f"{stops_ok}/{r.get('stops_total', 9)} (done {r.get('stops_done', 0)}) | {stops_vis}/{len(stops)} | {sc_pass} | "
            f"{r.get('mean_lat_err_m', '-')} | {r.get('p95_lat_err_m', '-')} | {r.get('wrong_way_s', '-')} | "
            f"{int(bool(r.get('collision')))} | {sc_n} | {'-' if tl_r is None else int(bool(tl_r))} | {r.get('ctl_fps_mean', '-')} | {r.get('aborted') or '-'} |"
        )
    last = reps_res[-1]
    lines += ["", "## Latest Rep — 9 Bus Stops", "", "| stop | err_m | gt_lat_m | dwell_s | boarded | status |", "|---|---|---|---|---|---|"]
    b_stops = ((last.get("route9_scenarios") or {}).get("boarding") or {}).get("stops") or {}
    for s in last.get("stops") or []:
        sid = s["id"]
        bs = b_stops.get(sid)
        btxt = f"{bs['boarded']}/{bs['spawned']}" if bs else "-"
        st = "SKIPPED" if s.get("skipped") else ("INCOMPLETE" if s.get("incomplete") else ("PASS" if abs(float(s.get("stop_err_m", 99))) <= 2.0 else "ERR>2m"))
        lines.append(f"| {sid} | {s.get('stop_err_m', '-')} | {s.get('stop_gt_lat_m', '-')} | {s.get('dwell_s', '-')} | {btxt} | {st} |")
    lines += ["", "## Latest Rep — 9 Scenarios", "", "| code | scenario | loc | status | metric |", "|---|---|---|---|---|"]
    for code, info in ((last.get("route9_scenarios") or {}).get("scenarios") or {}).items():
        metric = []
        for k in ("min_dist_m", "min_gap_m", "stop_err_m", "brake_reacted", "boarded", "reason"):
            if k in info and info[k] is not None:
                metric.append(f"{k}={info[k]}")
        lines.append(f"| {code} | {info.get('title')} | {info.get('loc')} | {info.get('status')} | {', '.join(metric) or '-'} |")
    return "\n".join(lines) + "\n"


def main():
    default_stop = "onnx" if os.path.isfile(os.path.join(REPO, "models", "busstop_det.onnx")) else "none"
    ap = argparse.ArgumentParser(description="Run strict GT benchmark for ROAD route9")
    ap.add_argument("--tag", default="bench")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--dump", type=int, default=0)
    ap.add_argument("--opt", action="append", default=[])
    ap.add_argument("--stop_det", default=default_stop, choices=["none", "cv", "onnx"])
    ap.add_argument("--no_real_signals", action="store_true")
    ap.add_argument("--out", default=os.path.join(REPO, "reports", "carla"))
    a = ap.parse_args()
    opts = a.opt or ["preset=hybrid_c_active"]
    real_sig = not a.no_real_signals
    cleanup_carla_world()
    reps_res = []
    for i in range(a.reps):
        print(f"=== Benchmark {a.tag} rep {i + 1}/{a.reps} (stop_det={a.stop_det}, real_signals={real_sig}) ===", flush=True)
        res = run_once(sys.executable, a.out, opts, dump_n=a.dump, real_signals=real_sig, stop_det=a.stop_det)
        reps_res.append(res)
        if "error" in res:
            cleanup_carla_world()
    jp = os.path.join(a.out, f"bench_{a.tag}.json")
    mp = os.path.join(a.out, f"bench_{a.tag}.md")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(dict(tag=a.tag, opts=opts, reps=reps_res), f, indent=2, ensure_ascii=False)
    md = format_md(a.tag, reps_res)
    with open(mp, "w", encoding="utf-8") as f:
        f.write(md)
    print(md, flush=True)
    print("BENCHMARK_SAVED", jp, mp, flush=True)


if __name__ == "__main__":
    main()
