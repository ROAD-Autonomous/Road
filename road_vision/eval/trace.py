"""Per-frame pedestrian/brake trace for one run.  python -m eval.trace OUT.csv SC_IDX NOISE 'k=v,..' [seed]
Prints first confirmed pedestrian (GT distance along road), braking start, min distance; writes the frame log CSV."""
import csv, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from eval.evaluator import run
from eval.sweep import _kv

def summary(fr):
    w = [f for f in fr if f["gt_dx"] is not None]                       # walker has started
    det = next((f for f in w if f["n_det"]), None)
    conf = next((f for f in w if f["conf_Z"] is not None and abs(f["conf_Y"]) < 9), None)
    hit = next((f for f in w if f["hit"]), None)
    brk = next((f for f in w if f["src"] == "ped" or (f["hit"] and f["a"] < -0.5)), None)
    return dict(walk_start_t=w[0]["t"] if w else None,
                first_det=det and dict(t=det["t"], gt_dx=det["gt_dx"], gt_d=det["gt_d"], v=det["v"]),
                first_conf=conf and dict(t=conf["t"], gt_dx=conf["gt_dx"], gt_d=conf["gt_d"], Z=conf["conf_Z"], v=conf["v"]),
                first_hit=hit and dict(t=hit["t"], gt_dx=hit["gt_dx"], gt_d=hit["gt_d"], v=hit["v"]),
                brake_start=brk and dict(t=brk["t"], gt_dx=brk["gt_dx"], v=brk["v"], a=brk["a"]),
                min_dist=min(f["dist"] for f in w) if w else None)

if __name__ == "__main__":
    out, i, noise, opts = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])), sys.argv[4]
    sc = ALL[i](noise); sc["opts"] = _kv(opts); sc["frame_log"] = True
    if len(sys.argv) > 5:
        sc["seed"] = int(sys.argv[5])
    r = run(sc)
    fr = r["_frames"]
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(fr[0])); wr.writeheader(); wr.writerows(fr)
    print(json.dumps(dict(opts=opts, ped_min=r.get("ped_min_dist_m"), **summary(fr))))
