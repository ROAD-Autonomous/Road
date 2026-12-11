"""HYBRID2: --rec_actors recordings -> YOLO-format detection labels + light-state list + target counts (training data
only; runs anywhere, no CARLA). CARLA 미검증: tested on synthetic recordings only.

  python -m carla_bridge.to_yolo REC_ROOT [REC_ROOT ...] --out DIR [--tl_states] [--val_frac 0.2 | --val PATTERN ...]
  python -m carla_bridge.to_yolo REC_ROOT ... --count_only            # target check, writes nothing
  python -m carla_bridge.to_yolo REC_ROOT ... --count_only --draw 30 --draw_dir DIR   # + box overlays to eyeball the
                                                                      # projection (DIR must be outside the recording)

A run = a folder with actors.jsonl + rgb/. Splits are whole runs (md5 of the run name < val_frac, or --val globs).
Kept object (KEEP): vis >= VIS_MIN (or vis None when the run had no segmentation), trunc <= TRUNC_MAX, box height >=
MIN_H[cls] px, dist <= MAX_D[cls] m.
Classes: 0 vehicle, 1 person, 2 traffic_light. --tl_states: 2 tl_red, 3 tl_yellow, 4 tl_green, 5 tl_unknown (a light
that does not control the ego lane is 'unknown': its lamps face another approach; Off / Unknown states too).
Outputs: DIR/images/{train,val}/<run>__<n>.jpg (hard link, copy if linking fails; the recording is not modified),
DIR/labels/{train,val}/<run>__<n>.txt, DIR/data.yaml, DIR/lights.jsonl (every kept light: image, bbox, state,
ego_lane, vis, split -> train/light_cls), DIR/manifest.json (counts)."""
import argparse, fnmatch, glob, hashlib, json, os, shutil
from collections import Counter

VIS_MIN, TRUNC_MAX = 0.10, 0.5
MIN_H = {"vehicle": 8.0, "person": 8.0, "traffic_light": 6.0}
MAX_D = {"vehicle": 80.0, "person": 50.0, "traffic_light": 80.0}
NAMES = ["vehicle", "person", "traffic_light"]
NAMES_TL = ["vehicle", "person", "tl_red", "tl_yellow", "tl_green", "tl_unknown"]
TL_CLS = {"Red": 2, "Yellow": 3, "Green": 4}
TARGETS = dict(car_frames=5000, person_frames=1500, light_frames=1500, red_yellow_frames=300)


def keep(o):
    if o.get("trunc", 0.0) > TRUNC_MAX or o.get("dist", 0.0) > MAX_D[o["cls"]]:
        return False
    x1, y1, x2, y2 = o["bbox"]
    if y2 - y1 < MIN_H[o["cls"]]:
        return False
    return o.get("vis") is None or o["vis"] >= VIS_MIN


def cls_id(o, tl_states):
    if o["cls"] != "traffic_light":
        return NAMES.index(o["cls"])
    if not tl_states:
        return 2
    return TL_CLS.get(o.get("state"), 5) if o.get("ego_lane") else 5


def find_runs(roots):
    out = []
    for r in roots:
        for p in sorted(glob.glob(os.path.join(r, "**", "actors.jsonl"), recursive=True)):
            out.append(os.path.dirname(p))
    return out


def split_of(run, val_frac, val_pats):
    name = os.path.basename(run.rstrip("/\\"))
    if val_pats:
        return "val" if any(fnmatch.fnmatch(name, p) for p in val_pats) else "train"
    return "val" if int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < val_frac else "train"


def read_actors(run):
    with open(os.path.join(run, "actors.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def frame_flags(objs):
    k = [o for o in objs if keep(o)]
    tl = [o for o in k if o["cls"] == "traffic_light"]
    return dict(car=any(o["cls"] == "vehicle" for o in k), person=any(o["cls"] == "person" for o in k), light=bool(tl),
                red_yellow=any(o.get("ego_lane") and o.get("state") in ("Red", "Yellow") for o in tl),
                red_yellow_any=any(o.get("state") in ("Red", "Yellow") for o in tl))


def counts(runs):
    c = Counter(); per = {}
    for run in runs:
        rc = Counter()
        for fr in read_actors(run):
            f = frame_flags(fr["objs"]); rc["frames"] += 1
            for k, v in f.items():
                rc[k + "_frames"] += int(v)
        per[os.path.basename(run.rstrip("/\\"))] = dict(rc); c.update(rc)
    tot = dict(c)
    check = {k: dict(n=tot.get(k, 0), target=t, ok=tot.get(k, 0) >= t) for k, t in TARGETS.items()}
    return dict(total=tot, targets=check, all_ok=all(v["ok"] for v in check.values()), runs=per)


def _place(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert(runs, out, tl_states=False, val_frac=0.2, val_pats=(), w=None, h=None):
    names = NAMES_TL if tl_states else NAMES
    for sp in ("train", "val"):
        os.makedirs(os.path.join(out, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", sp), exist_ok=True)
    man = dict(runs={}, objects=Counter(), images=Counter(), names=names)
    lf = open(os.path.join(out, "lights.jsonl"), "w", encoding="utf-8")
    for run in runs:
        rn = os.path.basename(run.rstrip("/\\")); sp = split_of(run, val_frac, val_pats)
        W, H = w, h
        if W is None:
            import cv2
            im0 = cv2.imread(os.path.join(run, "rgb", "000000.jpg"))
            H, W = im0.shape[:2]
        nimg = 0
        for fr in read_actors(run):
            n = fr["n"]; src = os.path.join(run, "rgb", f"{n:06d}.jpg")
            if not os.path.isfile(src):
                continue
            stem = f"{rn}__{n:06d}"
            lines = []
            for o in fr["objs"]:
                if not keep(o):
                    continue
                x1, y1, x2, y2 = o["bbox"]
                ci = cls_id(o, tl_states)
                lines.append(f"{ci} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                man["objects"][names[ci]] += 1
                if o["cls"] == "traffic_light":
                    lf.write(json.dumps(dict(image=src, run=rn, n=n, bbox=o["bbox"], state=o.get("state"),
                                             ego_lane=bool(o.get("ego_lane")), vis=o.get("vis"), dist=o.get("dist"), split=sp)) + "\n")
            _place(src, os.path.join(out, "images", sp, stem + ".jpg"))
            with open(os.path.join(out, "labels", sp, stem + ".txt"), "w") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))
            nimg += 1; man["images"][sp] += 1
        man["runs"][rn] = dict(split=sp, images=nimg)
    lf.close()
    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n" +
                 "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    man["objects"], man["images"] = dict(man["objects"]), dict(man["images"])
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, indent=1)
    return man


COL = {"vehicle": (0, 200, 255), "person": (255, 0, 255), "traffic_light": (0, 255, 0)}


def draw(runs, out, n=30, seed=0):
    """n overlay JPGs (kept boxes thick, dropped boxes thin grey; lights labelled with state / ego lane) from frames that
    have objects, spread over the runs. Writes only into `out`."""
    import random, cv2
    os.makedirs(out, exist_ok=True)
    cand = [(run, fr) for run in runs for fr in read_actors(run) if fr["objs"]]
    random.Random(seed).shuffle(cand)
    for run, fr in cand[:n]:
        im = cv2.imread(os.path.join(run, "rgb", f"{fr['n']:06d}.jpg"))
        if im is None:
            continue
        for o in fr["objs"]:
            x1, y1, x2, y2 = (int(round(v)) for v in o["bbox"])
            k = keep(o)
            cv2.rectangle(im, (x1, y1), (x2, y2), COL[o["cls"]] if k else (128, 128, 128), 2 if k else 1)
            if k:
                t = o["cls"][0] + (f" {o.get('state', '')[:1]}{'*' if o.get('ego_lane') else ''}" if o["cls"] == "traffic_light" else "")
                cv2.putText(im, f"{t} {o.get('vis')}", (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COL[o["cls"]], 1)
        cv2.imwrite(os.path.join(out, f"{os.path.basename(run.rstrip('/' + chr(92)))}__{fr['n']:06d}.jpg"), im)
    return min(n, len(cand))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tl_states", action="store_true")
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--val", action="append", default=[], help="run-name glob for the val split (repeatable)")
    ap.add_argument("--count_only", action="store_true")
    ap.add_argument("--draw", type=int, default=0); ap.add_argument("--draw_dir", default=None)
    a = ap.parse_args()
    runs = find_runs(a.roots)
    if not runs:
        raise SystemExit(f"no actors.jsonl under {a.roots} (record with --rec_actors)")
    c = counts(runs)
    print(f"actor counts: {len(runs)} runs, {c['total'].get('frames', 0)} frames")
    for k, v in c["targets"].items():
        print(f"  {k:18s} {v['n']:7d}  target >= {v['target']:5d}  {'OK' if v['ok'] else 'SHORT'}")
    print(f"  red_yellow_any_frames {c['total'].get('red_yellow_any_frames', 0)} (any light, not only the ego lane)")
    print("TARGETS " + ("ALL OK" if c["all_ok"] else "NOT MET"))
    if a.draw:
        if not a.draw_dir or any(os.path.abspath(a.draw_dir).startswith(os.path.abspath(r)) for r in a.roots):
            raise SystemExit("--draw needs --draw_dir outside the recording roots")
        print(f"overlays: {draw(runs, a.draw_dir, a.draw)} -> {a.draw_dir}")
    if a.count_only:
        return
    if not a.out:
        raise SystemExit("--out needed (or --count_only)")
    man = convert(runs, a.out, a.tl_states, a.val_frac, a.val)
    print(f"yolo -> {a.out}: images {man['images']}, objects {man['objects']}")
    print(f"val runs: {[k for k, v in man['runs'].items() if v['split'] == 'val']}")


if __name__ == "__main__":
    main()
