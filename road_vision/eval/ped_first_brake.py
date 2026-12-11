"""R13: first ped-brake time (s) per (scenario, noise, seed) with and without an opts override.
python -m eval.ped_first_brake OUT.json k=v[,k=v] [--sc 4,6]"""
import json, os, sys, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from eval.evaluator import run
from eval.sweep import _kv
from road_vision.control.planner import Controller


def job(a):
    i, noise, seed, opts = a
    first = []

    class Hook(Controller):
        def step(self, *args, **kw):
            out = super().step(*args, **kw)
            if not first and self.dbg.get("brake_src") == "ped":
                first.append(round(self.t_run, 2))
            return out
    sc = ALL[i](noise)
    if seed is not None:
        sc["seed"] = seed
    sc["opts"] = dict(opts)
    r = run(sc, controller_cls=Hook)
    return dict(scenario=r["scenario"], noise=noise, seed=seed, opts=opts, first_ped_brake_s=first[0] if first else None,
                ped_min_dist_m=r.get("ped_min_dist_m"), collision=r["collision"], unnecessary_brakes=r["unnecessary_brakes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("opts"); ap.add_argument("--sc", default="4,6")
    a = ap.parse_args()
    jobs = [(int(i), n, s, o) for o in ({}, _kv(a.opts)) for i in a.sc.split(",") for n in (False, True)
            for s in (None, 500, 501, 502, 503)]
    with Pool(int(os.environ.get("POOL", "2"))) as p:
        res = p.map(job, jobs)
    json.dump(res, open(a.out, "w"), indent=1)
    for k in sorted({(r["scenario"], r["noise"], str(r["seed"])) for r in res}):
        b, n = [r for r in res if (r["scenario"], r["noise"], str(r["seed"])) == k]
        print(k, "before", b["first_ped_brake_s"], b["ped_min_dist_m"], "after", n["first_ped_brake_s"], n["ped_min_dist_m"])
