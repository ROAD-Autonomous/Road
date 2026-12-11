"""HYBRID det_compare: object detection backends (blob vs yolo11n) on held-out recorder frames (offline, CARLA 미검증).
Each run is replayed open-loop through road_vision.control.planner.Controller (recorded speed, dt from the frame times)
once per backend, so each backend's detection stage sees the same per-frame inputs it gets at runtime (lane centre,
free space, motion compensation); the raw per-frame detections are captured. Traffic lights are scored per frame with
perception.traffic_light.detect_tl (blob) and perception.dl_detector.tl_boxes / detect_tl_yolo (yolo11n).
Ground truth used:
  boxes  (--gt DIR, per run DIR/<run>.jsonl {n, boxes: [{cls, box, Z}]}): precision / recall per class x distance bin
         (IoU >= 0.5 greedy). None on the Spark today (rec_r34 has no semantic / instance / actor-box data).
  frame  (always): rec_r34 route9 / route_ppt rows spawn no vehicles or walkers (eval/carla_run.py) and the expert's GT
         lead gap (xp_gap: nearest actor 0-60 m ahead within 2 m / 3 m of the path) is None on every frame, so every
         ego-lane vehicle detection and every person detection on such frames has no GT actor behind it: reported as
         unsupported detections per 1000 frames per class x distance bin (no precision / recall: no positives).
         Traffic lights: GT tl_state (ego inside a signal's trigger area: 'Green' / 'none' in rec_r34) -> per-frame
         recall of a lit green lamp on Green frames, wrong-colour rate on Green frames, red / yellow claims on 'none' frames.
  python -m eval.det_compare data/rec_r34 --runs train/wp/splits/m2_route9_holdout.json --out runs/hybrid/det --procs 10"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np

BINS = ((0, 10), (10, 20), (20, 40), (40, 1e9))
BIN_NAMES = ["0-10", "10-20", "20-40", "40+"]
CLASSES = ("vehicle", "person", "traffic_light")


def zbin(z):
    if z is None:
        return 0                                   # bottom-clipped = nearest
    for i, (a, b) in enumerate(BINS):
        if a <= z < b:
            return i
    return len(BINS) - 1


def iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx)); iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    u = aw * ah + bw * bh - ix * iy
    return ix * iy / u if u > 0 else 0.0


def match_pr(frames, thr=0.5):
    """frames: [(dets, gts)] with items dict(cls, box, Z). Greedy IoU matching per frame and class (dets by score).
    -> {cls: {bin: dict(tp, fp, fn, precision, recall)}}; a det's bin is its matched GT's bin (else its own Z)."""
    acc = {c: {b: dict(tp=0, fp=0, fn=0) for b in BIN_NAMES} for c in CLASSES}
    for dets, gts in frames:
        for c in CLASSES:
            D = sorted([d for d in dets if d["cls"] == c], key=lambda d: -d.get("score", 1.0))
            G = [g for g in gts if g["cls"] == c]; used = set()
            for d in D:
                best, bi = 0.0, None
                for i, g in enumerate(G):
                    if i not in used:
                        o = iou(d["box"], g["box"])
                        if o > best:
                            best, bi = o, i
                if bi is not None and best >= thr:
                    used.add(bi); acc[c][BIN_NAMES[zbin(G[bi].get("Z"))]]["tp"] += 1
                else:
                    acc[c][BIN_NAMES[zbin(d.get("Z"))]]["fp"] += 1
            for i, g in enumerate(G):
                if i not in used:
                    acc[c][BIN_NAMES[zbin(g.get("Z"))]]["fn"] += 1
    for c in acc:
        for b, r in acc[c].items():
            r["precision"] = round(r["tp"] / (r["tp"] + r["fp"]), 4) if r["tp"] + r["fp"] else None
            r["recall"] = round(r["tp"] / (r["tp"] + r["fn"]), 4) if r["tp"] + r["fn"] else None
    return acc


def replay(d, backend):
    """-> per-frame list of dict(n, vehicles, persons, tl) for one backend (Controller open loop on the recorded frames)."""
    import cv2
    from road_vision import config as C
    from road_vision.control import planner as P
    from road_vision.perception import dl_detector as DL
    from road_vision.perception.traffic_light import detect_tl
    from train.wp import traj as TJ
    C.OPTS.update(C.OPTS_DEFAULT); C.OPTS["det_backend"] = backend
    cap = {}
    rv, rp, ra = P.detect_vehicles, P.detect_peds_occluders, DL.detect_all

    def wv(*a, **k):
        r = rv(*a, **k); cap["v"] = r; return r

    def wp(*a, **k):
        r = rp(*a, **k); cap["p"] = r[0]; return r

    def wa(*a, **k):
        r = ra(*a, **k); cap["v"], cap["p"] = r[0], r[1]; return r
    P.detect_vehicles, P.detect_peds_occluders, DL.detect_all = wv, wp, wa
    try:
        L = sorted(TJ.load_labels(d), key=lambda x: x["t"])
        ctl = P.Controller(10.0, [])
        out, t_prev = [], None
        for x in L:
            img = cv2.imread(os.path.join(d, "rgb", f"{int(x['n']):06d}.jpg"))
            if img is None:
                continue
            dt = 0.1 if t_prev is None else max(x["t"] - t_prev, 1e-3); t_prev = x["t"]
            cap.clear()
            ctl.step(img, float(x["v"]), dt)
            veh = [dict(cls="vehicle", box=list(map(int, q["box"])), Z=q.get("Z_ground"), score=q.get("score", 1.0)) for q in cap.get("v", [])]
            per = [dict(cls="person", box=list(map(int, q["box"])), Z=q.get("Z"), score=q.get("score", 1.0)) for q in cap.get("p", [])]
            if backend == "blob":
                t = detect_tl(img); tls = [] if t is None else [dict(cls="traffic_light", box=list(t["box"]), Z=t["Z"], color=t["color"])]
            else:
                tls = [dict(cls="traffic_light", box=list(q["box"]), Z=q["Z"], color=q["color"], score=q["score"]) for q in DL.tl_boxes(img)]
            out.append(dict(n=int(x["n"]), t=x["t"], tl_gt=x.get("tl_state"), xp_gap=x.get("xp_gap"), vehicles=veh, persons=per, tl=tls))
        return out
    finally:
        P.detect_vehicles, P.detect_peds_occluders, DL.detect_all = rv, rp, ra


def run_one(args):
    d, out_dir = args
    os.environ.setdefault("DET_THREADS", "1")
    name = os.path.basename(os.path.normpath(d)); res = {}
    for be in ("blob", "yolo11n"):
        p = os.path.join(out_dir, f"{name}.{be}.json")
        if not os.path.exists(p):
            t0 = time.time(); fr = replay(d, be)
            json.dump(dict(run=name, backend=be, s=round(time.time() - t0, 1), frames=fr), open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
        res[be] = p
    return name, res


def frame_scores(per_run):
    """No-actor frames (xp_gap None): unsupported detections per 1000 frames per class x bin; TL per-frame scores."""
    out = {}
    for be, runs in per_run.items():
        n = 0; cnt = {c: [0] * len(BINS) for c in ("vehicle", "person")}; fr_any = {c: 0 for c in ("vehicle", "person")}
        g = dict(green_frames=0, green_hit=0, green_wrong=0, green_any_box=0, none_frames=0, none_red_yellow=0, none_any_box=0)
        for fr in runs:
            for f in fr:
                if f["xp_gap"] is None:
                    n += 1
                    for c, key in (("vehicle", "vehicles"), ("person", "persons")):
                        for q in f[key]:
                            cnt[c][zbin(q["Z"])] += 1
                        fr_any[c] += bool(f[key])
                cols = {q.get("color") for q in f["tl"]}
                if f["tl_gt"] == "Green":
                    g["green_frames"] += 1; g["green_hit"] += "green" in cols; g["green_wrong"] += bool(cols & {"red", "yellow"})
                    g["green_any_box"] += bool(f["tl"])
                elif f["tl_gt"] == "none":
                    g["none_frames"] += 1; g["none_red_yellow"] += bool(cols & {"red", "yellow"}); g["none_any_box"] += bool(f["tl"])
        g.update(green_recall=round(g["green_hit"] / max(g["green_frames"], 1), 4),
                 green_any_box_rate=round(g["green_any_box"] / max(g["green_frames"], 1), 4), green_wrong_rate=round(g["green_wrong"] / max(g["green_frames"], 1), 4),
                 none_red_yellow_rate=round(g["none_red_yellow"] / max(g["none_frames"], 1), 4),
                 none_any_box_rate=round(g["none_any_box"] / max(g["none_frames"], 1), 4))
        out[be] = dict(no_actor_frames=n,
                       unsupported_per_1000_frames={c: {b: round(1000 * cnt[c][i] / max(n, 1), 2) for i, b in enumerate(BIN_NAMES)} for c in cnt},
                       unsupported_counts={c: dict(zip(BIN_NAMES, cnt[c])) for c in cnt},
                       frames_with_any={c: fr_any[c] for c in fr_any}, traffic_light=g)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("rec_root"); ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--gt", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True); os.environ.setdefault("OMP_NUM_THREADS", "1")
    runs = json.load(open(a.runs))["test"] if a.runs.endswith(".json") else a.runs.split(",")
    t0 = time.time(); paths = {}
    with Pool(a.procs) as pool:
        for name, res in pool.imap_unordered(run_one, [(os.path.join(a.rec_root, r), a.out) for r in runs]):
            paths[name] = res; print(name, f"{time.time() - t0:.0f} s", flush=True)
    per_run = {be: [json.load(open(paths[r][be]))["frames"] for r in sorted(paths)] for be in ("blob", "yolo11n")}
    summ = dict(runs=sorted(paths), frames={be: sum(len(f) for f in v) for be, v in per_run.items()}, frame_gt=frame_scores(per_run),
                box_gt=None)
    if a.gt:
        summ["box_gt"] = {}
        for be, runs_ in per_run.items():
            pairs = []
            for r, fr in zip(sorted(paths), runs_):
                gt = {g["n"]: g["boxes"] for g in map(json.loads, open(os.path.join(a.gt, r + ".jsonl")))}
                pairs += [(f["vehicles"] + f["persons"] + f["tl"], gt.get(f["n"], [])) for f in fr if f["n"] in gt]
            summ["box_gt"][be] = match_pr(pairs)
    json.dump(summ, open(os.path.join(a.out, "det_compare.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
