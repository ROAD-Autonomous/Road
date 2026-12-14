"""HYBRID2 / V15 all-weather & day/night light-state samples for light_cls.onnx.

Sources:
  - from_lights(lights.jsonl): existing carla_bridge/to_yolo.py lights.jsonl (backward-compatible)
  - from_actors_roots(roots): directly loads --rec_actors runs across all weathers/night, tagging each crop with
    weather & is_adverse, plus optional hard-negative 'off' background crops (non-ego TLs + bright red/amber
    signs/taillights/streetlights above the horizon) so false boxes are classified as 'off'.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import cv2
import numpy as np

from road_vision.perception import light_cls as LC
from train.weather_aug import infer_is_adverse, infer_weather_tag

STATE = {"Red": "red", "Yellow": "yellow", "Green": "green", "Off": "off"}
LAMP_BGR = {"red": (40, 40, 245), "yellow": (30, 200, 250), "green": (90, 230, 60)}
POS = {"red": 0, "yellow": 1, "green": 2}


def load_tl_split_map(json_path: str | None = None) -> dict[tuple[int, int], str]:
    """Load exact Town10HD (tl_id, box_i) -> kind map ('vehicle_overhead'|'vehicle_pole'|'ped_crosswalk'|'ped_button_ignore')."""
    if json_path and os.path.isfile(json_path):
        raw = json.load(open(json_path, encoding="utf-8"))
        out = {}
        for tid_s, info in raw.items():
            tid = int(tid_s)
            for bx in info.get("boxes", []):
                out[(tid, int(bx["box_i"]))] = str(bx["kind"])
        if out:
            return out
    # Built-in verified Town10HD CARLA 0.9.15 deterministic fallback (matches town10_tl_split.json 100%)
    out = {}
    for tid in range(9, 24):
        out[(tid, 0)] = "vehicle_pole"
        out[(tid, 1)] = "vehicle_overhead"
        if tid in (9, 10):
            out[(tid, 2)] = "ped_crosswalk"
            out[(tid, 3)] = "ped_button_ignore"
        elif tid in (19, 21):
            out[(tid, 2)] = "vehicle_overhead"
            out[(tid, 3)] = "ped_crosswalk"
            out[(tid, 4)] = "ped_button_ignore"
        else:
            out[(tid, 2)] = "vehicle_overhead"
            out[(tid, 3)] = "ped_button_ignore"
    return out


def synth_ped_tl_samples(n: int = 1200, seed: int = 101) -> list[dict]:
    """Synthesize 2-lamp pedestrian crosswalk signal crops (red top-hand, green bottom-walker, off dark box)
    so light_cls.onnx classifies illuminated 2-lamp ped_tl boxes cleanly alongside 3-lamp vehicle signals."""
    rng = np.random.default_rng(seed)
    items = []
    states = ("red", "green", "off")
    for i in range(n):
        st = states[i % 3]
        h = int(rng.integers(18, 48))
        w = max(10, int(h * rng.uniform(0.75, 1.30)))
        bg = rng.integers(15, 180, 3)
        img = np.empty((int(h * 1.5), int(w * 1.6), 3), np.uint8)
        img[:] = bg
        x0, y0 = (img.shape[1] - w) // 2, (img.shape[0] - h) // 2
        house = tuple(int(v) for v in rng.integers(15, 55, 3))
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), house, -1)
        r = max(2, int(min(w, h) * 0.20))
        # Upper lamp = red (DON'T WALK), lower lamp = green (WALK)
        c_top = (x0 + w // 2, y0 + int(h * 0.30))
        c_bot = (x0 + w // 2, y0 + int(h * 0.72))
        cv2.circle(img, c_top, r, (22, 22, 22), -1)
        cv2.circle(img, c_bot, r, (22, 22, 22), -1)
        if st == "red":
            gain = float(rng.uniform(0.65, 1.0))
            col = tuple(int(c * gain) for c in (35, 55, 245))
            cv2.circle(img, c_top, r, col, -1)
        elif st == "green":
            gain = float(rng.uniform(0.65, 1.0))
            col = tuple(int(c * gain) for c in (120, 235, 70))
            cv2.circle(img, c_bot, r, col, -1)
        if rng.random() < 0.5:
            img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.3, 1.1)))
        img = np.clip(img.astype(np.float32) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
        crop = LC.crop(img, (x0, y0, w, h))
        if crop is not None:
            items.append(dict(crop=crop, y=LC.CLASSES.index(st), weather="ped_synth", is_adverse=(i % 2 == 1), run="ped_synth"))
    return items


def _weather_tag(path: str) -> str:
    return infer_weather_tag(path)


def from_lights(path, min_h=6.0, vis_min=0.1, nonego_as_off=False):
    out = {"train": [], "val": []}
    offs = {"train": [], "val": []}
    cache = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        is_off = (not r.get("ego_lane")) or r.get("state") in ("Off", "Unknown")
        if is_off and not nonego_as_off:
            continue
        st = "off" if is_off else STATE.get(r.get("state"))
        if st is None:
            continue
        x1, y1, x2, y2 = r["bbox"]
        if y2 - y1 < min_h or (r.get("vis") is not None and r["vis"] < vis_min):
            continue
        im = cache.get(r["image"])
        if im is None:
            cache.clear()
            im = cache[r["image"]] = cv2.imread(r["image"])
        if im is None:
            continue
        c = LC.crop(im, (x1, y1, x2 - x1, y2 - y1))
        if c is not None:
            sp = "val" if r.get("split") == "val" else "train"
            if is_off:
                offs[sp].append((c, LC.CLASSES.index("off")))
            else:
                out[sp].append((c, LC.CLASSES.index(st)))
    if nonego_as_off:
        for sp in ("train", "val"):
            cap = int(1.5 * len(out[sp]))
            sel = offs[sp]
            if cap > 0 and len(sel) > cap:
                step = len(sel) / float(cap)
                sel = [sel[int(i * step)] for i in range(cap)]
            out[sp].extend(sel)
    return out


def _box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6) + max((b[2] - b[0]) * (b[3] - b[1]), 1e-6) - inter
    return inter / max(ua, 1e-6)


def from_actors_roots(roots, min_h=6.0, vis_min=0.10, max_dist=65.0, hard_neg_per_frame=1, seed=42, tl_split_json=None):
    """Load traffic-light crops directly from CARLA --rec_actors runs with per-weather split & hard-negative 'off' mining.

    Uses verified Town10HD (tl_id, box_i) split so:
      - vehicle_overhead & vehicle_pole ego_lane lit heads -> exact red/yellow/green labels
      - ped_crosswalk unlit CARLA boxes -> 'off' (plus synthetic 2-lamp red/green/off ped_tl crops in train)
      - ped_button_ignore waist buttons -> strictly excluded from lit positives!
    """
    tl_split = load_tl_split_map(tl_split_json)
    run_dirs = []
    for root in roots:
        if not os.path.exists(root):
            continue
        for p in sorted(glob.glob(os.path.join(root, "**", "actors.jsonl"), recursive=True)):
            run_dirs.append(os.path.dirname(p))
    run_dirs = sorted(set(run_dirs))
    if not run_dirs:
        return {"train": [], "val": []}

    # Group runs by weather to guarantee BOTH clear and adverse runs in train and val!
    by_w = {}
    for d in run_dirs:
        by_w.setdefault(_weather_tag(d), []).append(d)

    val_runs = set()
    tail_val_runs = set()
    for wtag, ds in sorted(by_w.items()):
        sizes = {d: sum(1 for ln in open(os.path.join(d, "actors.jsonl"), encoding="utf-8") if ln.strip()) for d in ds}
        tot_w = sum(sizes.values())
        whole_cand = [d for d in ds if 0.10 * tot_w <= sizes[d] <= 0.35 * tot_w]
        if len(ds) >= 3 and len(whole_cand) >= 2:
            val_runs.add(whole_cand[-1])
            for d in ds:
                if d != whole_cand[-1] and sizes[d] > 0.35 * tot_w:
                    tail_val_runs.add(d)
        else:
            for d in ds:
                tail_val_runs.add(d)

    rng = np.random.default_rng(seed)
    pos_out = {"train": [], "val": []}
    off_out = {"train": [], "val": []}

    for d in run_dirs:
        wtag = _weather_tag(d)
        is_adv = infer_is_adverse(d)
        rn = os.path.basename(os.path.normpath(d))
        lines = [ln for ln in open(os.path.join(d, "actors.jsonl"), encoding="utf-8") if ln.strip()]
        cut = int(round(0.82 * len(lines))) if d in tail_val_runs else len(lines)

        for idx_l, ln in enumerate(lines):
            sp = "val" if (d in val_runs or idx_l >= cut) else "train"
            row = json.loads(ln)
            rgb_p = os.path.join(d, "rgb", f"{int(row['n']):06d}.jpg")
            if not os.path.isfile(rgb_p):
                continue
            tls = [o for o in row.get("objs", []) if o.get("cls") == "traffic_light"]
            if not tls and idx_l % 10 != 0:
                continue
            im = cv2.imread(rgb_p)
            if im is None:
                continue
            H, W = im.shape[:2]
            tl_boxes_all = [o["bbox"] for o in tls]

            for o in tls:
                x1, y1, x2, y2 = o["bbox"]
                bw, bh = x2 - x1, y2 - y1
                if bh < min_h or float(o.get("dist", 0.0)) > max_dist:
                    continue
                if o.get("vis") is not None and float(o["vis"]) < vis_min:
                    continue
                kind = None
                if "id" in o and "box_i" in o:
                    kind = tl_split.get((int(o["id"]), int(o["box_i"])))
                # Strictly drop waist-height pedestrian pushbuttons (never lit vehicle signals!)
                if kind == "ped_button_ignore":
                    continue
                # Town10HD ped_crosswalk static meshes are unlit -> treat cleanly as 'off' (never mislabel as lit R/Y/G!)
                if kind == "ped_crosswalk":
                    c = LC.crop(im, (x1, y1, bw, bh))
                    if c is not None:
                        off_out[sp].append(dict(crop=c, y=LC.CLASSES.index("off"), weather=wtag, is_adverse=is_adv, run=rn))
                    continue
                if kind is None and o.get("ego_lane") and (bw / max(bh, 1.0)) > 0.72:
                    continue
                is_off = (not o.get("ego_lane")) or o.get("state") in ("Off", "Unknown", None)
                st = "off" if is_off else STATE.get(o.get("state"))
                if st is None:
                    continue
                # Extract clean crop (+ slight random jitter copy during training for yellow/rare classes!)
                c = LC.crop(im, (x1, y1, x2 - x1, y2 - y1))
                if c is None:
                    continue
                item = dict(crop=c, y=LC.CLASSES.index(st), weather=wtag, is_adverse=is_adv, run=rn)
                if is_off:
                    off_out[sp].append(item)
                else:
                    pos_out[sp].append(item)
                    # Add jittered crops on training set for robustness to YOLO box offsets (especially rare yellow!)
                    n_jit = 2 if (sp == "train" and st == "yellow") else (1 if sp == "train" else 0)
                    bw, bh = x2 - x1, y2 - y1
                    for _ in range(n_jit):
                        jx = float(rng.uniform(-0.14, 0.14) * bw)
                        jy = float(rng.uniform(-0.12, 0.12) * bh)
                        sc = float(rng.uniform(0.88, 1.16))
                        cj = LC.crop(im, (x1 + jx, y1 + jy, bw * sc, bh * sc))
                        if cj is not None:
                            pos_out[sp].append(dict(crop=cj, y=LC.CLASSES.index(st), weather=wtag, is_adverse=is_adv, run=rn))

            # Mine hard-negative background 'off' patches (bright signs/streetlights/red walls above horizon)
            if sp == "train" and hard_neg_per_frame > 0 and idx_l % 3 == 0:
                upper = im[:int(H * 0.56), :]
                # Find bright reddish/yellowish pixels in upper half (red signs, brake lights, streetlamps)
                hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
                cand_m = (hsv[:, :, 2] >= 170) & (hsv[:, :, 1] >= 70)
                ys, xs = np.where(cand_m)
                if len(ys) > 10:
                    for _ in range(hard_neg_per_frame):
                        k = int(rng.integers(0, len(ys)))
                        cy, cx = int(ys[k]), int(xs[k])
                        bh = float(rng.uniform(10.0, 28.0))
                        bw = bh * float(rng.uniform(0.32, 0.55))
                        bx = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
                        if any(_box_iou(bx, tb) > 0.05 for tb in tl_boxes_all):
                            continue
                        cn = LC.crop(im, (bx[0], bx[1], bw, bh))
                        if cn is not None:
                            off_out[sp].append(dict(crop=cn, y=LC.CLASSES.index("off"), weather=wtag, is_adverse=is_adv, run=rn))

    out = {"train": [], "val": []}
    for sp in ("train", "val"):
        out[sp].extend(pos_out[sp])
        cap = int(1.6 * max(len(pos_out[sp]), 100))
        sel = off_out[sp]
        if len(sel) > cap:
            step = len(sel) / float(cap)
            sel = [sel[int(i * step)] for i in range(cap)]
        out[sp].extend(sel)
    # Mix synthetic 2-lamp illuminated ped_tl crops into train so real/lit ped signals classify cleanly too
    out["train"].extend(synth_ped_tl_samples(n=1500, seed=seed + 77))
    return out


def synth_crop(rng, state):
    h = int(rng.integers(18, 60))
    w = max(6, int(h * rng.uniform(0.32, 0.45)))
    bg = rng.integers(60, 230, 3)
    img = np.empty((int(h * 1.6), int(w * 2.2), 3), np.uint8)
    img[:] = bg
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    x0, y0 = (img.shape[1] - w) // 2, (img.shape[0] - h) // 2
    house = (30, 170, 210) if rng.random() < 0.4 else tuple(int(v) for v in rng.integers(15, 60, 3))
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), house, -1)
    r = max(2, int(w * 0.32))
    for k in range(3):
        cy = y0 + int(h * (k + 0.5) / 3)
        cv2.circle(img, (x0 + w // 2, cy), r, (25, 25, 25), -1)
    if state != "off":
        cy = y0 + int(h * (POS[state] + 0.5) / 3)
        gain = rng.uniform(0.6, 1.0)
        cv2.circle(img, (x0 + w // 2, cy), r, tuple(int(c * gain) for c in LAMP_BGR[state]), -1)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.2))
    jx, jy = rng.normal(0, 0.06 * w), rng.normal(0, 0.06 * h)
    return img, (x0 + jx, y0 + jy, w, h)


def synthetic(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        st = LC.CLASSES[i % 4]
        img, box = synth_crop(rng, st)
        out.append((LC.crop(img, box), LC.CLASSES.index(st)))
    return out
