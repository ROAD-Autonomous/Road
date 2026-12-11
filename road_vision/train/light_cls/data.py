"""HYBRID2 light-state samples.
- from_lights(lights.jsonl of carla_bridge/to_yolo.py): one sample per kept light box whose lamps face the ego
  (ego_lane True); CARLA state Red / Yellow / Green -> red / yellow / green, Off -> off; Unknown and non-ego lights
  are skipped (their state is not visible from the bus). Split = the whole-run split written by to_yolo.
- synthetic(n, seed): drawn light crops (dark housing, one lit disc at top / middle / bottom, or none = off) with
  random size, blur, brightness, background and a yellow-housing share; ONLY for checking the pipeline end to end, not a
  stand-in for CARLA data."""
import json
import cv2
import numpy as np
from road_vision.perception import light_cls as LC

STATE = {"Red": "red", "Yellow": "yellow", "Green": "green", "Off": "off"}
LAMP_BGR = {"red": (40, 40, 245), "yellow": (30, 200, 250), "green": (90, 230, 60)}
POS = {"red": 0, "yellow": 1, "green": 2}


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
            cache.clear(); im = cache[r["image"]] = cv2.imread(r["image"])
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


def synth_crop(rng, state):
    h = int(rng.integers(18, 60)); w = max(6, int(h * rng.uniform(0.32, 0.45)))
    bg = rng.integers(60, 230, 3)
    img = np.empty((int(h * 1.6), int(w * 2.2), 3), np.uint8); img[:] = bg
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    x0, y0 = (img.shape[1] - w) // 2, (img.shape[0] - h) // 2
    house = (30, 170, 210) if rng.random() < 0.4 else tuple(int(v) for v in rng.integers(15, 60, 3))   # Town10: yellow housings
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
