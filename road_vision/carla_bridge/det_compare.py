"""R8-27 item 2 (CARLA 미검증): collect + autolabel CARLA frames once, then evaluate the classical blob detector and
YOLO11n (det_backend=yolo, same downstream pipeline) on the SAME frames against the SAME CARLA ground truth.

  collect : runs carla_bridge/collect_autolabel.py with --keep_empty (consecutive clips: the blob detector needs motion-
            compensated differencing over time, so every tick is saved) -> OUT/images, OUT/labels, OUT/meta.jsonl
  evaluate: per clip (consecutive CARLA frames) a fresh road_vision Controller is stepped with the frame and the logged ego
            speed, once per backend. Its detection outputs (vehicles: dbg dets, pedestrians: dbg pdets, beside-the-corridor
            vehicles: dbg occ) are matched to GT boxes (IoU >= 0.5, greedy by IoU). GT is restricted to the pipeline's area of
            responsibility (range <= 45 m, |lateral| <= 8.5 m: the sidewalk footprint ROI) for both backends alike.
            Metrics per class (person / vehicle) and range band (0-15, 15-30, 30-45 m): precision, recall, mean |range error|
            (detected Z vs the GT nearest-face camera depth).
  -> reports/carla/detcmp_<stamp>.json / .md

python -m carla_bridge.det_compare collect --out autolabel_cmp --frames 1200
python -m carla_bridge.det_compare evaluate --data autolabel_cmp"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from road_vision import config as C
from carla_bridge import textio as T

BANDS = ((0.0, 15.0), (15.0, 30.0), (30.0, 45.0))
Z_MAX, Y_MAX, IOU_MIN = 45.0, 8.5, 0.5

def load(data):
    meta = [json.loads(l) for l in open(os.path.join(data, "meta.jsonl"), encoding="utf-8") if l.strip()]
    clips, cur = [], []
    for m in meta:
        if cur and m["frame"] != cur[-1]["frame"] + 1:
            clips.append(cur); cur = []
        cur.append(m)
    if cur:
        clips.append(cur)
    return clips

def gt_objects(m):
    out = []
    for o in m["objects"]:
        x0, y0, x1, y1 = o["box"]
        Z = float(o["z_cam_m"]); Y = (C.CX - (x0 + x1) / 2) * Z / C.F
        if Z <= Z_MAX and abs(Y) <= Y_MAX:
            out.append(dict(cls="person" if o["cls"] == 0 else "vehicle", box=(x0, y0, x1, y1), Z=Z))
    return out

def det_objects(dbg):
    out = []
    for d in dbg.get("dets", []):
        out.append(dict(cls="vehicle", box=d["box"], Z=d.get("Z_ground"), score=d.get("score")))
    for d in dbg.get("occ", []):
        out.append(dict(cls="vehicle", box=d["box"], Z=d.get("Z"), score=d.get("score")))
    for d in dbg.get("pdets", []):
        out.append(dict(cls="person", box=d["box"], Z=d.get("Z"), score=d.get("score")))
    for d in out:
        x, y, w, h = d["box"]; d["box"] = (x, y, x + w, y + h)
    return out

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0

def band(Z):
    for i, (lo, hi) in enumerate(BANDS):
        if Z is not None and lo <= Z < hi:
            return i
    return None

def match(gts, dets):
    """Greedy IoU matching within a class. Returns (matched pairs, unmatched gt, unmatched det)."""
    pairs = sorted(((iou(g["box"], d["box"]), i, j) for i, g in enumerate(gts) for j, d in enumerate(dets)
                    if g["cls"] == d["cls"]), reverse=True)
    ug, ud, mp = set(range(len(gts))), set(range(len(dets))), []
    for v, i, j in pairs:
        if v < IOU_MIN:
            break
        if i in ug and j in ud:
            ug.discard(i); ud.discard(j); mp.append((gts[i], dets[j]))
    return mp, [gts[i] for i in ug], [dets[j] for j in ud]

CLS = ("person", "vehicle")

def confusion_update(conf, pr, ngt, gts, dets):
    """Class-agnostic greedy IoU match for the confusion matrix (rows GT person/vehicle/bg, cols det person/vehicle/bg)
    and per-detection PR records (cls, band, score, tp). Band = GT band if matched, else the detection's own range band."""
    pairs = sorted(((iou(g["box"], d["box"]), i, j) for i, g in enumerate(gts) for j, d in enumerate(dets)), reverse=True)
    ug, ud = set(range(len(gts))), set(range(len(dets)))
    for v, i, j in pairs:
        if v < IOU_MIN:
            break
        if i in ug and j in ud:
            ug.discard(i); ud.discard(j); g, d = gts[i], dets[j]; b = band(g["Z"])
            if b is None:
                continue
            conf[b][CLS.index(g["cls"])][CLS.index(d["cls"])] += 1
            pr.append([d["cls"], b, d.get("score"), int(d["cls"] == g["cls"])])
    for i in ug:
        if band(gts[i]["Z"]) is not None:
            conf[band(gts[i]["Z"])][CLS.index(gts[i]["cls"])][2] += 1
    for j in ud:
        b = band(dets[j]["Z"])
        if b is not None:
            conf[b][2][CLS.index(dets[j]["cls"])] += 1
            pr.append([dets[j]["cls"], b, dets[j].get("score"), 0])
    for g in gts:
        if band(g["Z"]) is not None:
            ngt[g["cls"]][band(g["Z"])] += 1

def evaluate(data, backends=("blob", "yolo"), limit=None):
    from road_vision.control.planner import Controller
    clips = load(data)
    res = {}
    for be in backends:
        acc = {(c, b): dict(tp=0, fn=0, fp=0, zerr=[]) for c in ("person", "vehicle") for b in range(len(BANDS))}
        n, t_ms = 0, []
        conf = [[[0] * 3 for _ in range(3)] for _ in BANDS]; pr = []; ngt = {c: [0] * len(BANDS) for c in CLS}
        for clip in clips:
            C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, det_backend=be)
            ctl = Controller(10.0, [], True)
            for m in clip:
                img = cv2.imread(os.path.join(data, "images", m["img"] + ".png"))
                t0 = time.perf_counter(); ctl.step(img, float(m["ego_speed"])); t_ms.append((time.perf_counter() - t0) * 1000)
                gts, dts = gt_objects(m), det_objects(ctl.dbg)
                confusion_update(conf, pr, ngt, gts, dts)
                mp, ug, ud = match(gts, dts)
                for g, d in mp:
                    b = band(g["Z"]); a = acc[(g["cls"], b)]; a["tp"] += 1
                    if d["Z"] is not None:
                        a["zerr"].append(abs(d["Z"] - g["Z"]))
                for g in ug:
                    acc[(g["cls"], band(g["Z"]))]["fn"] += 1
                for d in ud:
                    b = band(d["Z"])
                    if b is not None:
                        acc[(d["cls"], b)]["fp"] += 1
                n += 1
                if limit and n >= limit:
                    break
            if limit and n >= limit:
                break
        rows = []
        for (c, b), a in acc.items():
            P = a["tp"] / (a["tp"] + a["fp"]) if a["tp"] + a["fp"] else None
            R = a["tp"] / (a["tp"] + a["fn"]) if a["tp"] + a["fn"] else None
            rows.append(dict(cls=c, band=f"{BANDS[b][0]:.0f}-{BANDS[b][1]:.0f} m", tp=a["tp"], fp=a["fp"], fn=a["fn"],
                             precision=None if P is None else round(P, 3), recall=None if R is None else round(R, 3),
                             range_err_m=round(float(np.mean(a["zerr"])), 2) if a["zerr"] else None))
        res[be] = dict(frames=n, ms_mean=round(float(np.mean(t_ms)), 1) if t_ms else None, rows=rows,
                       confusion=dict(bands=[f"{lo:.0f}-{hi:.0f} m" for lo, hi in BANDS], labels=["person", "vehicle", "bg"], m=conf),
                       pr_records=pr, n_gt=ngt)
    return res

def write(res, out, data):
    os.makedirs(out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jp, mp = os.path.join(out, f"detcmp_{stamp}.json"), os.path.join(out, f"detcmp_{stamp}.md")
    T.dump_json(dict(data=os.path.abspath(data), iou_min=IOU_MIN, z_max=Z_MAX, y_max=Y_MAX, results=res), jp)
    L = ["# blob vs YOLO11n on the same CARLA frames (same pipeline downstream, same GT)\n",
         "| backend | class | band | TP | FP | FN | precision | recall | mean range err m |", "|---|---|---|---|---|---|---|---|---|"]
    for be, r in res.items():
        for x in r["rows"]:
            L.append(f"| {be} | {x['cls']} | {x['band']} | {x['tp']} | {x['fp']} | {x['fn']} | {x['precision']} | {x['recall']} | {x['range_err_m']} |")
    L.append("")
    L += [f"- {be}: {r['frames']} frames, controller step {r['ms_mean']} ms mean (detection + full pipeline, this CPU)" for be, r in res.items()]
    T.write_text(mp, "\n".join(L) + "\n")
    return jp, mp

def main():
    T.utf8_stdio()
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect"); c.add_argument("--out", default="autolabel_cmp"); c.add_argument("--frames", type=int, default=1200)
    c.add_argument("--map", default="Town10HD_Opt"); c.add_argument("--seed", type=int, default=7)
    e = sub.add_parser("evaluate"); e.add_argument("--data", default="autolabel_cmp"); e.add_argument("--limit", type=int, default=None)
    e.add_argument("--backends", default="blob,yolo"); e.add_argument("--out", default=os.path.join(ROOT, "reports", "carla"))
    a = ap.parse_args()
    if a.cmd == "collect":
        cmd = [sys.executable, os.path.join(ROOT, "carla_bridge", "collect_autolabel.py"), "--map", a.map, "--frames", str(a.frames),
               "--every", "1", "--keep_empty", "--seed", str(a.seed), "--out", a.out]
        sys.exit(subprocess.call(cmd))
    res = evaluate(a.data, tuple(a.backends.split(",")), a.limit)
    jp, mp = write(res, a.out, a.data)
    try:
        from carla_bridge import det_plots
        figs = det_plots.plot(jp)
    except ImportError as e:                                     # plots need matplotlib; the json/md are already written
        figs = [f"(그림 생략: {e}; pip install matplotlib 후 python -m carla_bridge.det_plots {jp})"]
    print("wrote", jp, mp, *figs)

if __name__ == "__main__":
    main()
