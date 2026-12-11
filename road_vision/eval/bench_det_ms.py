"""R7DL: solo per-frame detection-stage time (ms), blob vs YOLO11n ONNX (CPU). Same 300 frames of s1_jaywalk noise ON,
bus driven by the default controller. blob = ctl.prof['blob'] (vehicle + pedestrian/occluder blobs);
yolo = dl_detector.detect_all (preprocess + ONNX inference + NMS + mapping). Also full controller step ms.
python -m eval.bench_det_ms OUT.json   (run alone: no other sim processes)"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from sim.world import Bus, Renderer, EGO_D
from road_vision import config as C
from road_vision.control.planner import Controller
from road_vision.perception import dl_detector as D
from eval.evaluator import nav_distances

def frames(n=300):
    sc = ALL[4](True); C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    road = sc["road"]; x, y, p = road.pose(sc["start_s"], EGO_D)
    bus = Bus(x, y, p, sc["v0"], 2); peds = sc["peds"]
    rend = Renderer(road, sc["stop_s"], sc["seed"], True, sc["cars"], peds, sc.get("crosswalk_s"))
    ctl = Controller(sc["cruise"], sc["commands"], True, nav_dist=nav_distances(sc))
    out, hint, t = [], 0, 0.0
    for _ in range(n):
        cx, cy, _ = bus.camera(); sf, _, _ = road.project(cx, cy, hint); _, _, hint = road.project(bus.x, bus.y, hint)
        img = rend.render(bus, sf, t); [q.step(sf, 0.05) for q in peds]
        out.append((img, bus.v)); st, ac = ctl.step(img, bus.v); bus.step(st, ac, 0.05); t += 0.05
    return out, sc

def stats(a):
    a = np.array(a) * 1000
    return dict(mean=round(float(a.mean()), 2), p95=round(float(np.percentile(a, 95)), 2), n=len(a))

if __name__ == "__main__":
    fr, sc = frames()
    res = {}
    for backend in ("blob", "yolo"):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, det_backend=backend)
        ctl = Controller(sc["cruise"], sc["commands"], True, nav_dist=nav_distances(sc))
        step, det = [], []
        for img, v in fr:
            t0 = time.perf_counter(); ctl.step(img, v); step.append(time.perf_counter() - t0); det.append(ctl.prof["blob"] / 1000)
        res[f"{backend}_ctl_step"], res[f"{backend}_det_stage"] = stats(step[20:]), stats(det[20:])
    for size in ("384x640", "192x320"):
        for th in (2, 8):
            D._sess.clear(); os.environ["DET_THREADS"] = str(th)
            D.yolo_raw(fr[0][0], size=size)
            ts = []
            for img, _ in fr:
                t0 = time.perf_counter(); D.yolo_raw(img, size=size); ts.append(time.perf_counter() - t0)
            res[f"yolo_raw_{size}_threads{th}"] = stats(ts[20:])
    res["machine"] = f"{os.cpu_count()} vCPU box, solo (no other sim process), DET_THREADS=2 for ctl rows"
    print(json.dumps(res, indent=1)); json.dump(res, open(sys.argv[1], "w"), indent=1)
