"""R14-3: scoring / tuning harness for road_vision.perception.shelter.CvShelterDetector on the stop frames a CARLA
route row writes (reports/carla/stops_<row>_<ts>/stops_frames.csv + <stop>_<t>.png; columns file, t, stop_id, hint_m,
gt_dist_m, v, state; gt_dist_m = GT route distance bus front -> stop point).

For every parameter set of the grid:
  - detect on every frame; err = dist_m - gt_dist_m
  - offset_m is fitted as the median of (gt - Z) over detections with |gt - Z| < FIT_M (the shelter near edge -> stop
    point offset is unknown until real frames exist), then the frames are scored with it
  - hit = |err| <= TOL_M, false = a detection with |err| > GATE_M (StopManager.DET_GATE_M: it would be accepted and
    pull the stop point), recall over frames with gt in [Z_LO, Z_HI]
  - rank = recall - 2 * false_rate (a false accepted detection moves the stop; a miss only falls back to the hint)
Writes <out>.json (all sets, best first), <out>_frames.csv (best set, per frame, with every candidate feature) and
<out>_best_params.json (the best set + fitted offset_m; copy it to carla_bridge/shelter_params.json to use it with
eval.carla_run --stop_det cv).

python -m eval.shelter_score DIR [DIR ...] [--out reports/r14/shelter_score] [--grid '{"edge_thr":[30,40,60]}']
No real CARLA stop frames exist yet (R13 route_ppt ended before the first stop): until they do this runs on synthetic
frames only (tests/test_r14_shelter.py). CARLA 미검증."""
import argparse, csv, itertools, json, os, sys
import numpy as np
import cv2
from road_vision.perception.shelter import CvShelterDetector, DEFAULT

TOL_M, GATE_M, FIT_M = 2.0, 15.0, 10.0
Z_LO, Z_HI = 8.0, 45.0
GRID = dict(edge_thr=[30.0, 40.0, 60.0], score_min=[0.45, 0.55, 0.7], v_len=[10, 12, 16])


def load(dirs):
    rows = []
    for d in dirs:
        with open(os.path.join(d, "stops_frames.csv"), encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                img = cv2.imread(os.path.join(d, r["file"]))
                if img is None:
                    continue
                rows.append(dict(dir=d, file=r["file"], stop_id=r["stop_id"], gt=float(r["gt_dist_m"]),
                                 hint=float(r["hint_m"]), img=img))
    return rows


def score(rows, params):
    det = CvShelterDetector(**{**params, "offset_m": 0.0})
    raw = [det.detect(r["img"]) for r in rows]
    z = [(r["gt"] - d["dist_m"]) for r, d in zip(rows, raw) if d is not None and abs(r["gt"] - d["dist_m"]) < FIT_M]
    off = float(np.median(z)) if z else 0.0
    inr = [Z_LO <= r["gt"] <= Z_HI for r in rows]
    per, hits, false, errs = [], 0, 0, []
    for r, d, i in zip(rows, raw, inr):
        e = None if d is None else d["dist_m"] + off - r["gt"]
        hit = e is not None and abs(e) <= TOL_M
        fal = e is not None and abs(e) > GATE_M
        hits += hit and i; false += fal
        if e is not None and not fal:
            errs.append(abs(e))
        per.append(dict(file=r["file"], stop_id=r["stop_id"], gt_dist_m=r["gt"], hint_m=r["hint"],
                        dist_m=None if d is None else round(d["dist_m"] + off, 2), err_m=None if e is None else round(e, 2),
                        conf=None if d is None else round(d["conf"], 3), hit=int(hit), false=int(fal),
                        **({} if d is None else {f"f_{k}": round(float(v), 3) for k, v in d["feat"].items()})))
    n_in, n = max(1, sum(inr)), max(1, len(rows))
    m = dict(params=params, offset_m=round(off, 2), frames=len(rows), frames_in_range=sum(inr), detections=sum(d is not None for d in raw),
             recall=round(hits / n_in, 3), false_rate=round(false / n, 3),
             mae_m=round(float(np.mean(errs)), 2) if errs else None)
    m["rank"] = round(m["recall"] - 2 * m["false_rate"], 3)
    return m, per


def grid_sets(grid):
    keys = sorted(grid)
    for vals in itertools.product(*(grid[k] for k in keys)):
        yield dict(zip(keys, vals))


def run(dirs, out, grid=None):
    rows = load(dirs)
    if not rows:
        raise SystemExit(f"no stop frames under {dirs}")
    res, best_per = [], None
    for p in grid_sets(grid or GRID):
        m, per = score(rows, p)
        res.append(m)
        if best_per is None or m["rank"] > max(r["rank"] for r in res[:-1]):
            best_per = per
    res.sort(key=lambda m: -m["rank"])
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(dict(dirs=dirs, tol_m=TOL_M, gate_m=GATE_M, z_range=[Z_LO, Z_HI], defaults=DEFAULT, sets=res,
                   note="CARLA 미검증 unless the dirs are CARLA stop dumps"), open(out + ".json", "w", encoding="utf-8"), indent=1)
    json.dump({**res[0]["params"], "offset_m": res[0]["offset_m"]}, open(out + "_best_params.json", "w", encoding="utf-8"), indent=1)
    keys = sorted({k for r in best_per for k in r}, key=lambda k: (k.startswith("f_"), k))
    with open(out + "_frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(best_per)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+"); ap.add_argument("--out", default=os.path.join("reports", "r14", "shelter_score"))
    ap.add_argument("--grid", default=None, help="JSON dict param -> list (default: a 27-set grid)")
    a = ap.parse_args(argv)
    res = run(a.dirs, a.out, json.loads(a.grid) if a.grid else None)
    for m in res[:5]:
        print(m["rank"], "recall", m["recall"], "false", m["false_rate"], "mae", m["mae_m"], "offset", m["offset_m"], m["params"])
    print("->", a.out + ".json", a.out + "_frames.csv", a.out + "_best_params.json")


if __name__ == "__main__":
    main(sys.argv[1:])
