"""Moving drive-by pedestrian recall per distance bin (noise on), per detection config, on S1/S2/S3 sequences.
Detection = a pedestrian blob within |dZ| < max(1.5, 0.15 Z) and |dY| < 1.0 m of a GT pedestrian (camera frame).
Also counts per-frame false ped/occluder candidates on lane_keep (no pedestrians).
python -m eval.bench_recall reports/r4/recall.json"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from sim.world import Bus, Renderer, EGO_D
from road_vision import config as C
from road_vision.control.planner import Controller

CFG = {"R3": dict(mc=False, row_filter=True, lit=True, stopbox_excl=False),
       "rowfilter_off": dict(mc=False, row_filter=False, lit=True, stopbox_excl=False),
       "mc_only": dict(mc=True, row_filter=False, lit=False),
       "R4_all": {}}
BINS = [(6, 8), (8, 15), (15, 25), (25, 45)]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def job(a):
    cfg, i = a
    sc = ALL[i](True)
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, **CFG[cfg])
    road = sc["road"]; x, y, p = road.pose(sc["start_s"], EGO_D)
    bus = Bus(x, y, p, sc["v0"], 2); peds = sc.get("peds", []); cars = sc["cars"]
    rend = Renderer(road, sc["stop_s"], sc["seed"], True, cars, peds, sc.get("crosswalk_s"))
    ctl = Controller(sc["cruise"], sc["commands"])
    hit = {b: [0, 0] for b in BINS}; fp = 0; frames = 0; hint = 0; t = 0.0
    while t < sc["max_t"]:
        cx, cy, _ = bus.camera(); sf, dcam, _ = road.project(cx, cy, hint); _, _, hint = road.project(bus.x, bus.y, hint)
        if sf > sc["end_s"]:
            break
        img = rend.render(bus, sf, t); [q.step(sf, 0.05) for q in peds]
        st, ac = ctl.step(img, bus.v); frames += 1
        pd = ctl.dbg["pdets"]
        matched = set()
        for q in peds:
            Z, Y = q.s - sf, q.d - dcam
            lc = np.polyval(ctl.dbg["center"], Z) if ctl.dbg["center"] is not None else 0.0
            if not (-5.8 < Y - lc < 5.5):
                continue
            for b in BINS:
                if b[0] <= Z < b[1]:
                    ok = [k for k, d in enumerate(pd) if abs(d["Z"] - Z) < max(1.5, 0.15 * Z) and abs(d["Y"] - Y) < 1.0]
                    hit[b][1] += 1; hit[b][0] += bool(ok); matched |= set(ok)
        fp += len([k for k in range(len(pd)) if k not in matched and not any(abs(q.s - sf - pd[k]["Z"]) < 3 for q in peds)])
        if i == 0:
            fp += len(ctl.dbg["occ"])
        bus.step(st, ac, 0.05); [c.step(t, 0.05) for c in cars]; t += 0.05
    return dict(config=cfg, scenario=sc["name"], frames=frames, false_cands=fp,
                recall={f"{a}-{b}m": (h[0], h[1]) for (a, b), h in hit.items()})

if __name__ == "__main__":
    jobs = [(c, i) for c in CFG for i in (0, 4, 5, 6)]
    with Pool(8) as p:
        res = p.map(job, jobs)
    for r in res:
        print(json.dumps(r))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
