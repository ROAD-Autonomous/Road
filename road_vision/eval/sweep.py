"""Ablation / bisection runner (no frames).  python -m eval.sweep OUT.json 'name|k=v,k=v|sidewalks=0' ... --sc 0,1 --noise 1
Each config string: label|opts overrides|scenario-level overrides. Values: 0/1 -> bool."""
import json, os, sys, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from eval.evaluator import run

KEYS = ["scenario", "noise", "collision", "unnecessary_brakes", "unnecessary_by_src", "lane_departures",
        "mean_lat_err_m", "max_lat_err_m", "stop_err_m", "min_gap_m", "ped_min_dist_m", "ped_collision", "phantom_max_run_s", "ctl_fps_mean",
        "route_complete", "time_ratio", "route_goal", "sim_time_s",
        "alt_expected", "alt_declared", "alt_ok", "stop_target_m", "box_occ_min", "box_occ_max", "box_occ_n",
        "departed", "depart_t_s", "last_board_t_s", "depart_delay_s", "depart_with_pax", "depart_with_side_car", "mirror_frames"]

def _kv(t):
    out = {}
    for a in filter(None, t.split(",")):
        k, v = a.split("=")
        try:
            out[k] = bool(int(v)) if v in ("0", "1") else (int(v) if v.isdigit() else float(v))
        except ValueError:
            out[k] = v                                   # R7DL: string option (e.g. det_backend=yolo)
    return out

def job(a):
    label, i, noise = a
    parts = (label.split("|") + ["", ""])[:3]
    sc = ALL[i](noise)
    sc["opts"] = _kv(parts[1])
    for k, v in _kv(parts[2]).items():
        sc[k] = v
    r = run(sc)
    r = {k: r.get(k) for k in KEYS}
    r["config"] = parts[0]
    return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("cfg", nargs="+")
    ap.add_argument("--sc", default=",".join(str(i) for i in range(len(ALL)))); ap.add_argument("--noise", default="0,1")
    a = ap.parse_args()
    jobs = [(c, int(i), bool(int(n))) for c in a.cfg for i in a.sc.split(",") for n in a.noise.split(",")]
    with Pool(int(os.environ.get("POOL", "4"))) as p:
        res = p.map(job, jobs)
    for r in res:
        print(json.dumps(r, ensure_ascii=False))
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
