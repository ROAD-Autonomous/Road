"""python -m eval.run_all  -> reports/results.json, reports/frames/*.png, reports/*_stop_log.csv
R6 freeze: SEEDS="500,501,502,503" POOL=3 -> every scenario x OFF/ON x (base + seeds); frames/logs only for base."""
import json, os, platform, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from eval.evaluator import run, pitch_table

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FR = os.path.join(ROOT, "reports", "frames")

def verdict(r):
    ok = not r["collision"] and r["unnecessary_brakes"] == 0 and r["lane_departures"] == 0 and r["route_complete"]
    ok = ok and r.get("alt_ok") is not False
    if r["scenario"] == "lane_keep" or r["scenario"].startswith(("s4", "s6")):
        ok = ok and r["mean_lat_err_m"] <= 0.3
    if r["scenario"].startswith(("s4", "s6")):
        ok = ok and r["stop_err_m"] is not None and abs(r["stop_err_m"]) <= 0.5
    if r["scenario"].startswith("s5"):          # S5: stop at the line, board, depart safely
        ok = ok and r["mean_lat_err_m"] <= 0.3 and r["stop_err_m"] is not None and abs(r["stop_err_m"]) <= 0.5
        ok = ok and r.get("departed") and not r.get("depart_with_pax") and not r.get("depart_with_side_car")
    if r["scenario"].startswith("s10"):        # R8-4b: stop at the line on red, never cross on red
        ok = ok and not r.get("tl_red_run") and r["stop_err_m"] is not None and abs(r["stop_err_m"]) <= 0.5
    if "min_gap_m" in r and r["min_gap_m"] is not None:
        ok = ok and r["min_gap_m"] >= 2.0
    if "ped_min_dist_m" in r:
        ok = ok and r["ped_min_dist_m"] >= 2.0 and not r["ped_collision"]
    return ok

def job(args):
    i, noise, occ, seed = args
    sc = ALL[i](noise)
    if seed is not None:
        sc["seed"] = seed
    if not occ:
        sc["occlusion_limit"] = False
        sc["name"] += "_NO_OCC_LIMIT"
    base = seed is None
    r = run(sc, FR if base else None, os.path.join(ROOT, "reports") if base else None)
    r["config"], r["seed"] = ("base" if base else f"s{seed}"), sc["seed"]
    return r

if __name__ == "__main__":
    os.makedirs(FR, exist_ok=True)
    seeds = [None] + [int(x) for x in os.environ.get("SEEDS", "").split(",") if x]
    i_s3 = [k for k, f in enumerate(ALL) if f.__name__ == "s3_occluded"][0]
    jobs = [(i, n, True, sd) for sd in seeds for i in range(len(ALL)) for n in (False, True)] + [(i_s3, False, False, None)]
    with Pool(int(os.environ.get("POOL", "3"))) as p:
        res = p.map(job, jobs)
    traces = {}
    for r in res:
        pl = r.pop("_pitch_log")
        for k in [k for k in r if k.startswith("_") and k != "_trace"]:
            r.pop(k)
        if "_trace" in r and r["config"] != "base":
            r.pop("_trace")
        if "_trace" in r:
            traces[f"{r['scenario']}_{'noise' if r['noise'] else 'clean'}"] = r.pop("_trace")
        if r["scenario"] == "lane_keep" and r["noise"] and r["config"] == "base":
            pt = pitch_table(pl)
        r["pass"] = verdict(r) if "NO_OCC" not in r["scenario"] else "reference(비교용)"
        r["fps_target_20_met"] = r["ctl_fps_mean"] >= 20
        print(json.dumps(r, ensure_ascii=False))
    print("PITCH", json.dumps(pt))
    json.dump(dict(machine=f"{platform.machine()} box CPU, {os.environ.get('POOL', '3')} parallel scenario processes", seeds=["base"] + [f"s{x}" for x in seeds[1:]], results=res, pitch_table=pt),
              open(os.path.join(ROOT, "reports", "results.json"), "w"), ensure_ascii=False, indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, tr in traces.items():
        d, v = zip(*tr)
        ax.plot(d, v, label=k)
    ax.invert_xaxis(); ax.set_xlabel("GT distance bus front -> parked van rear [m]"); ax.set_ylabel("bus speed [m/s]")
    ax.set_title("S3 occlusion: sight-distance limit v <= sqrt(2 a d) (synthetic)"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FR, "s3_occlusion_speed.png"), dpi=110)
