"""Phase 1 Multi-Weather & Night CARLA Data Collection + Verified Spark Streamer.

Collects:
  - Set C (Dual-Camera Bus-Stop Crops): WetNoon, HardRainNoon, ClearNight, HardRainNight
    -> spark:~/rv35/incoming/setC_busstop_dual.tar
  - Set B (Targeted s=160..255m Right-Turn Recovery for stop2 -> s=208m -> stop3):
    ClearNoon, HardRainNoon, ClearNight (5 reps each = 15 runs)
    -> spark:~/rv35/incoming/setB_recovery_s170_245.tar
  - Set A (Full-Lap Route9 Driving + Semantic Seg + Actors + Real Signals):
    Each weather streamed immediately to spark:~/rv35/incoming/setA_<Weather>.tar

Enforces C: drive free space >= 25 GB before every recording and deletes local raw dirs
ONLY after remote SHA256 + byte-size verification succeeds on DGX Spark.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from eval.benchmark_road import cleanup_carla_world
from eval.stream_to_spark import check_disk_guard, free_gb, stream_dir_to_spark


RAW_ROOT = os.path.join(REPO, "reports", "carla", "_raw_collect")


def _run(cmd, cwd=REPO):
    print(">>>", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def collect_set_c(py_exe, weathers=("WetNoon", "HardRainNoon", "ClearNight", "HardRainNight"),
                  step_m=0.75, reps_per_d=2, settle_ticks=2, seed_base=100, stream=True, delete=True):
    check_disk_guard()
    base = os.path.join(RAW_ROOT, "setC")
    os.makedirs(base, exist_ok=True)
    src_dirs, prefixes = [], []
    for i, w in enumerate(weathers):
        check_disk_guard()
        cleanup_carla_world()
        out_w = os.path.join(base, w)
        if os.path.isdir(out_w):
            shutil.rmtree(out_w)
        cmd = [
            py_exe, "-m", "carla_bridge.collect_native_kinematic",
            "--weather", w,
            "--out", out_w,
            "--seed", str(seed_base + i * 17),
            "--step_m", str(step_m),
            "--reps_per_d", str(reps_per_d),
            "--settle_ticks", str(settle_ticks),
        ]
        _run(cmd)
        src_dirs.append(out_w)
        prefixes.append(w)

    if stream:
        info = stream_dir_to_spark(
            src_dirs, "setC_busstop_dual.tar", arc_prefixes=prefixes,
            exclude_dirs=(), delete_after_verify=delete,
        )
        return info
    return dict(local_dirs=src_dirs)


def collect_set_b(py_exe, weathers=("ClearNoon", "HardRainNoon", "ClearNight"),
                  reps=5, start_s=160.0, end_s=255.0, seed_base=200, stream=True, delete=True):
    check_disk_guard()
    base = os.path.join(RAW_ROOT, "setB")
    os.makedirs(base, exist_ok=True)
    src_dirs, prefixes = [], []
    for i, w in enumerate(weathers):
        check_disk_guard()
        cleanup_carla_world()
        out_w = os.path.join(base, w)
        if os.path.isdir(out_w):
            shutil.rmtree(out_w)
        os.makedirs(out_w, exist_ok=True)
        cmd = [
            py_exe, "-m", "eval.carla_run",
            "--rows", "route9",
            "--large_map",
            "--start_s", str(start_s),
            "--end_s", str(end_s),
            "--reps", str(reps),
            "--jitter", "1.2,8",
            "--driver", "expert",
            "--recovery", "lat=1:3.5,yaw=12,gap=18:35,w=3,hold=1.5:3.5,win=170:245,turns=1",
            "--rec_hz", "10",
            "--weather", w,
            "--seed", str(seed_base + i * 31),
            "--opt", "stopgo=true",
            "--record", out_w,
            "--out", os.path.join(RAW_ROOT, "_logs_setB"),
        ]
        _run(cmd)
        src_dirs.append(out_w)
        prefixes.append(w)

    if stream:
        info = stream_dir_to_spark(
            src_dirs, "setB_recovery_s170_245.tar", arc_prefixes=prefixes,
            exclude_dirs=("inst",), delete_after_verify=delete,
        )
        return info
    return dict(local_dirs=src_dirs)


def collect_set_a_one(py_exe, weather, seed=300, npc_vehicles=12, npc_walkers=20,
                      stream=True, delete=True):
    check_disk_guard()
    cleanup_carla_world()
    base = os.path.join(RAW_ROOT, "setA")
    out_w = os.path.join(base, weather)
    if os.path.isdir(out_w):
        shutil.rmtree(out_w)
    os.makedirs(out_w, exist_ok=True)
    cmd = [
        py_exe, "-m", "eval.carla_run",
        "--rows", "route9",
        "--large_map",
        "--driver", "expert",
        "--expert_noise", "triangular:steer=0.3,p=0.1",
        "--record", out_w,
        "--rec_hz", "10",
        "--rec_actors",
        "--no_save_inst",
        "--real_signals",
        "--npc_vehicles", str(int(npc_vehicles)),
        "--npc_walkers", str(int(npc_walkers)),
        "--weather", weather,
        "--seed", str(int(seed)),
        "--opt", "stopgo=true",
        "--out", os.path.join(RAW_ROOT, "_logs_setA"),
    ]
    _run(cmd)

    # Sanity-check recorded run integrity before streaming
    runs = sorted(glob.glob(os.path.join(out_w, "*", "actors.jsonl")))
    if not runs:
        raise RuntimeError(f"Set A {weather}: actors.jsonl missing under {out_w}")
    rdir = os.path.dirname(runs[-1])
    n_rgb = len(glob.glob(os.path.join(rdir, "rgb", "*.jpg")))
    n_seg = len(glob.glob(os.path.join(rdir, "seg", "*.png")))
    n_act = sum(1 for _ in open(runs[-1], encoding="utf-8"))
    tl_n = veh_n = ped_n = 0
    for line in open(runs[-1], encoding="utf-8"):
        objs = json.loads(line).get("objs", [])
        tl_n += sum(1 for o in objs if o.get("cls") == "traffic_light")
        veh_n += sum(1 for o in objs if o.get("cls") == "vehicle")
        ped_n += sum(1 for o in objs if o.get("cls") == "person")
    print(
        f"  SET_A_CHECK {weather}: rgb={n_rgb} seg={n_seg} actor_frames={n_act} "
        f"objs(tl={tl_n}, veh={veh_n}, ped={ped_n})",
        flush=True,
    )
    if n_rgb < 500 or n_seg < 500 or tl_n < 100:
        raise RuntimeError(f"Set A {weather} sanity failed: rgb={n_rgb}, seg={n_seg}, tl={tl_n}")

    tar_name = f"setA_{weather}.tar"
    if stream:
        info = stream_dir_to_spark(
            [out_w], tar_name, arc_prefixes=[weather],
            exclude_dirs=("inst",), delete_after_verify=delete,
        )
        info.update(weather=weather, rgb=n_rgb, seg=n_seg, tl=tl_n, veh=veh_n, ped=ped_n)
        return info
    return dict(weather=weather, local_dir=out_w, rgb=n_rgb, seg=n_seg, tl=tl_n, veh=veh_n, ped=ped_n)


def collect_set_b_nightrain(py_exe, reps=8, start_s=85.0, end_s=255.0, seed_base=601,
                            stream=True, delete=True):
    """Collect targeted wet-night s=85..255m recovery (both neg-e right-curb-hugging & pos-e) + dark-rain actors."""
    check_disk_guard()
    base = os.path.join(RAW_ROOT, "setB_nightrain")
    os.makedirs(base, exist_ok=True)
    src_dirs, prefixes = [], []

    # 1-2. Targeted wet-night glare & recovery sweeps across s=85..255m (MidRainyNight + HardRainNight)
    # curb=1 enables -0.5..-1.5m right-curb-hugging AND +0.5..+1.6m kicks specifically through s=115..170m bend into stop2
    for i, w in enumerate(("MidRainyNight", "HardRainNight")):
        check_disk_guard()
        cleanup_carla_world()
        out_w = os.path.join(base, f"{w}_rcv")
        if os.path.isdir(out_w):
            shutil.rmtree(out_w)
        os.makedirs(out_w, exist_ok=True)
        cmd = [
            py_exe, "-m", "eval.carla_run",
            "--rows", "route9",
            "--large_map",
            "--start_s", str(start_s),
            "--end_s", str(end_s),
            "--reps", str(reps),
            "--jitter", "1.4,10",
            "--driver", "expert",
            "--recovery", "lat=0.5:1.6,yaw=12,gap=12:22,w=3,hold=1.5:3.0,win=85:255,turns=1,curb=1",
            "--rec_hz", "10",
            "--rec_actors",
            "--no_save_inst",
            "--real_signals",
            "--npc_vehicles", "10",
            "--npc_walkers", "18",
            "--weather", w,
            "--seed", str(seed_base + i * 50),
            "--opt", "stopgo=true",
            "--record", out_w,
            "--out", os.path.join(RAW_ROOT, "_logs_setB_nr"),
        ]
        _run(cmd)
        src_dirs.append(out_w)
        prefixes.append(f"{w}_rcv")

    # 3. Extra HardRainNight full-lap pass (seed=707) with route9_scen9 S1-S9 + NPCs for rich dark-rain ped/veh actors
    check_disk_guard()
    cleanup_carla_world()
    out_hrn = os.path.join(base, "HardRainNight_scen9")
    if os.path.isdir(out_hrn):
        shutil.rmtree(out_hrn)
    os.makedirs(out_hrn, exist_ok=True)
    cmd_hrn = [
        py_exe, "-m", "eval.carla_run",
        "--rows", "route9",
        "--large_map",
        "--route9_scen9",
        "--driver", "expert",
        "--expert_noise", "triangular:steer=0.25,p=0.1",
        "--record", out_hrn,
        "--rec_hz", "10",
        "--rec_actors",
        "--no_save_inst",
        "--real_signals",
        "--npc_vehicles", "14",
        "--npc_walkers", "26",
        "--weather", "HardRainNight",
        "--seed", "707",
        "--opt", "stopgo=true",
        "--out", os.path.join(RAW_ROOT, "_logs_setB_nr"),
    ]
    _run(cmd_hrn)
    src_dirs.append(out_hrn)
    prefixes.append("HardRainNight_scen9")

    # Summary check across all collected sub-runs (including e_cam_m neg/pos coverage in s=110..175m)
    n_rgb = n_seg = n_act = tl_n = veh_n = ped_n = 0
    bend_neg_e = bend_pos_e = bend_tot = 0
    for d in src_dirs:
        n_rgb += len(glob.glob(os.path.join(d, "*", "rgb", "*.jpg")))
        n_seg += len(glob.glob(os.path.join(d, "*", "seg", "*.png")))
        for lp_ in glob.glob(os.path.join(d, "*", "labels.jsonl")):
            for line in open(lp_, encoding="utf-8"):
                row = json.loads(line)
                sf = float(row.get("route_s") or 0.0)
                ec = float(row.get("e_cam_m") or 0.0)
                if 110.0 <= sf <= 175.0:
                    bend_tot += 1
                    if ec <= -0.4:
                        bend_neg_e += 1
                    elif ec >= 0.4:
                        bend_pos_e += 1
        for ap_ in glob.glob(os.path.join(d, "*", "actors.jsonl")):
            for line in open(ap_, encoding="utf-8"):
                n_act += 1
                objs = json.loads(line).get("objs", [])
                tl_n += sum(1 for o in objs if o.get("cls") == "traffic_light")
                veh_n += sum(1 for o in objs if o.get("cls") == "vehicle")
                ped_n += sum(1 for o in objs if o.get("cls") == "person")
    print(
        f"  SET_B_NIGHTRAIN_CHECK: rgb={n_rgb} seg={n_seg} actor_frames={n_act} "
        f"objs(tl={tl_n}, veh={veh_n}, ped={ped_n}) "
        f"bend_s110_175(tot={bend_tot}, neg_e<=-0.4={bend_neg_e}, pos_e>=+0.4={bend_pos_e})",
        flush=True,
    )

    if stream:
        info = stream_dir_to_spark(
            src_dirs, "setB_nightrain_recovery.tar", arc_prefixes=prefixes,
            exclude_dirs=("inst",), delete_after_verify=delete,
        )
        info.update(rgb=n_rgb, seg=n_seg, actor_frames=n_act, tl=tl_n, veh=veh_n, ped=ped_n,
                    bend_s110_175=dict(tot=bend_tot, neg_e=bend_neg_e, pos_e=bend_pos_e))
        return info
    return dict(local_dirs=src_dirs, rgb=n_rgb, seg=n_seg, actor_frames=n_act, tl=tl_n, veh=veh_n, ped=ped_n,
                bend_s110_175=dict(tot=bend_tot, neg_e=bend_neg_e, pos_e=bend_pos_e))


def collect_set_c_nightrain(py_exe, weathers=("MidRainyNight", "ClearNight", "HardRainNight"),
                            step_m=0.75, reps_per_d=2, settle_ticks=2, seed_base=400,
                            stream=True, delete=True):
    check_disk_guard()
    base = os.path.join(RAW_ROOT, "setC_nightrain")
    os.makedirs(base, exist_ok=True)
    src_dirs, prefixes = [], []
    for i, w in enumerate(weathers):
        check_disk_guard()
        cleanup_carla_world()
        out_w = os.path.join(base, w)
        if os.path.isdir(out_w):
            shutil.rmtree(out_w)
        cmd = [
            py_exe, "-m", "carla_bridge.collect_native_kinematic",
            "--weather", w,
            "--out", out_w,
            "--seed", str(seed_base + i * 29),
            "--step_m", str(step_m),
            "--reps_per_d", str(reps_per_d),
            "--settle_ticks", str(settle_ticks),
        ]
        _run(cmd)
        src_dirs.append(out_w)
        prefixes.append(w)

    if stream:
        info = stream_dir_to_spark(
            src_dirs, "setC_busstop_nightrain.tar", arc_prefixes=prefixes,
            exclude_dirs=(), delete_after_verify=delete,
        )
        return info
    return dict(local_dirs=src_dirs)


def main():
    ap = argparse.ArgumentParser(description="Orchestrate Phase 1 multi-weather/night CARLA data collection")
    ap.add_argument("--phase", choices=["setC", "setB", "setA", "setB_nightrain", "setC_nightrain", "all"], required=True)
    ap.add_argument("--weathers", default=None, help="Comma-separated weather list override")
    ap.add_argument("--reps", type=int, default=5, help="Set B reps per weather (default 5)")
    ap.add_argument("--npc_vehicles", type=int, default=12)
    ap.add_argument("--npc_walkers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=300)
    ap.add_argument("--no_stream", action="store_true")
    ap.add_argument("--keep_local", action="store_true")
    a = ap.parse_args()

    py_exe = sys.executable
    wlist = [w.strip() for w in a.weathers.split(",") if w.strip()] if a.weathers else None
    print(f"Start Phase 1 collection (phase={a.phase}, C: free={free_gb():.2f} GB)", flush=True)

    if a.phase in ("setC", "all"):
        ws = tuple(wlist) if (wlist and a.phase == "setC") else ("WetNoon", "HardRainNoon", "ClearNight", "HardRainNight")
        res_c = collect_set_c(py_exe, weathers=ws, stream=not a.no_stream, delete=not a.keep_local)
        print("RESULT_SETC", json.dumps(res_c), flush=True)

    if a.phase in ("setB", "all"):
        ws = tuple(wlist) if (wlist and a.phase == "setB") else ("ClearNoon", "HardRainNoon", "ClearNight")
        res_b = collect_set_b(py_exe, weathers=ws, reps=a.reps, stream=not a.no_stream, delete=not a.keep_local)
        print("RESULT_SETB", json.dumps(res_b), flush=True)

    if a.phase == "setB_nightrain":
        res_bn = collect_set_b_nightrain(py_exe, reps=a.reps, stream=not a.no_stream, delete=not a.keep_local)
        print("RESULT_SETB_NIGHTRAIN", json.dumps(res_bn), flush=True)

    if a.phase == "setC_nightrain":
        ws = tuple(wlist) if wlist else ("MidRainyNight", "ClearNight", "HardRainNight")
        res_cn = collect_set_c_nightrain(py_exe, weathers=ws, stream=not a.no_stream, delete=not a.keep_local)
        print("RESULT_SETC_NIGHTRAIN", json.dumps(res_cn), flush=True)

    if a.phase in ("setA", "all"):
        ws = tuple(wlist) if (wlist and a.phase == "setA") else (
            "HardRainNoon", "ClearNight", "HardRainNight", "WetNoon", "MidRainyNoon", "ClearNoon"
        )
        for i, w in enumerate(ws):
            res_a = collect_set_a_one(
                py_exe, w, seed=a.seed + i * 41,
                npc_vehicles=a.npc_vehicles, npc_walkers=a.npc_walkers,
                stream=not a.no_stream, delete=not a.keep_local,
            )
            print("RESULT_SETA", json.dumps(res_a), flush=True)


if __name__ == "__main__":
    main()
