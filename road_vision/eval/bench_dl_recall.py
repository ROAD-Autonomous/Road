"""R7DL: per-frame detection recall vs sim ground truth, blob (as run in the closed loop) vs COCO YOLO11n (same frames).
The bus is driven by the default (blob) controller; every 4th frame YOLO also runs on the same image.
GT objects counted: pedestrians and vehicles 6-45 m ahead (camera frame) and |Y| < 8.5 m.
Match: a detection of the right kind with |dZ| < max(1.5, 0.15 Z) and |dY| < 1.0 m (ped) / 1.5 m (vehicle),
Z from the box bottom row (Z = f H / (y_b - y_h)) for both backends. YOLO is evaluated at several score thresholds.
python -m eval.bench_dl_recall reports/r7dl/recall.json   (synthetic sim, CARLA 미검증)"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from sim.world import Bus, Renderer, EGO_D
from road_vision import config as C
from road_vision.control.planner import Controller
from road_vision.perception import dl_detector as D
from eval.evaluator import nav_distances

CONFS = (0.25, 0.10, 0.05)
SCS = (2, 3, 4, 5, 6, 7, 10)        # s7, s8, s1, s2, s3, s6_stop_blocked, s5n_side_car
BINS = [(6, 15), (15, 25), (25, 45)]

def zy(box):
    x, y, w, h = box
    r = y + h - C.CY
    if r < 3 or y + h >= C.IMG_H - 1:
        return None
    Z = C.F * C.CAM_H / r
    return Z, (C.CX - (x + w / 2)) * Z / C.F

def hit(dets, Z, Y, ytol):
    return any(abs(dz - Z) < max(1.5, 0.15 * Z) and abs(dy - Y) < ytol for dz, dy in dets)

def job(a):
    i, noise = a
    sc = ALL[i](noise)
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    road = sc["road"]; x, y, p = road.pose(sc["start_s"], EGO_D)
    bus = Bus(x, y, p, sc["v0"], 2 if noise else 0); peds = sc.get("peds", []); cars = sc["cars"]
    rend = Renderer(road, sc["stop_s"], sc["seed"], noise, cars, peds, sc.get("crosswalk_s"))
    ctl = Controller(sc["cruise"], sc["commands"], sc.get("occlusion_limit", True), nav_dist=nav_distances(sc))
    keys = ["blob"] + [f"yolo@{c}" for c in CONFS]
    cnt = {k: {kind: {f"{a}-{b}m": [0, 0] for a, b in BINS} for kind in ("ped", "veh")} for k in keys}
    fp = {k: 0 for k in keys}
    hint, t, n, frames = 0, 0.0, 0, 0
    while t < sc["max_t"]:
        cx, cy, _ = bus.camera(); sf, dcam, _ = road.project(cx, cy, hint); _, _, hint = road.project(bus.x, bus.y, hint)
        if sf > sc["end_s"]:
            break
        img = rend.render(bus, sf, t); [q.step(sf, 0.05) for q in peds]
        st, ac = ctl.step(img, bus.v)
        if n % 4 == 0:
            frames += 1
            gt = [("ped", q.s - sf, q.d - dcam) for q in peds] + [("veh", c.s - sf, c.d - dcam) for c in cars]
            gt = [g for g in gt if 6 <= g[1] < 45 and abs(g[2]) < 8.5]
            dets = {"blob": dict(ped=[(d["Z"], d["Y"]) for d in ctl.pdets_raw],
                                 veh=[v for v in (zy(d["box"]) for d in ctl.dbg["dets"] + ctl.dbg["occ"]) if v])}
            raw = D.yolo_raw(img, conf=min(CONFS))
            for c in CONFS:
                dets[f"yolo@{c}"] = dict(ped=[v for v in (zy(b) for k, s, b in raw if k == 0 and s >= c) if v],
                                         veh=[v for v in (zy(b) for k, s, b in raw if k != 0 and s >= c) if v])
            for k in keys:
                used = 0
                for kind, Z, Y in gt:
                    for a_, b_ in BINS:
                        if a_ <= Z < b_:
                            h = hit(dets[k][kind], Z, Y, 1.0 if kind == "ped" else 1.5)
                            cnt[k][kind][f"{a_}-{b_}m"][0] += h; cnt[k][kind][f"{a_}-{b_}m"][1] += 1
                fp[k] += sum(not any(abs(dz - Z) < max(1.5, 0.15 * Z) and abs(dy - Y) < 1.5 for _, Z, Y in gt)
                             for kind in ("ped", "veh") for dz, dy in dets[k][kind])
        bus.step(st, ac, 0.05); [c.step(t, 0.05) for c in cars]; t += 0.05; n += 1
    return dict(scenario=sc["name"], noise=noise, frames=frames, recall=cnt, unmatched_dets=fp)

if __name__ == "__main__":
    os.environ.setdefault("DET_THREADS", "2")
    with Pool(int(os.environ.get("POOL", "3"))) as p:
        res = p.map(job, [(i, n) for i in SCS for n in (False, True)])
    tot = {}
    for r in res:
        for k, kinds in r["recall"].items():
            for kind, bins in kinds.items():
                for b, (h, m) in bins.items():
                    t_ = tot.setdefault(k, {}).setdefault(kind, {}).setdefault(b, [0, 0]); t_[0] += h; t_[1] += m
        print(json.dumps(r))
    print("TOTAL", json.dumps(tot))
    json.dump(dict(per_run=res, total=tot), open(sys.argv[1], "w"), indent=1)
