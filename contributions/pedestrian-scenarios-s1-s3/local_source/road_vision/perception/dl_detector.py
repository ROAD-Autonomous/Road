"""R7DL: pretrained deep detector backend (OPTS det_backend="yolo").
YOLO11n, COCO-pretrained (Ultralytics), exported to ONNX and run with ONNX Runtime on CPU. No fine-tuning on sim data.
Only the *detection* stage is replaced. Its output uses the same dicts as the blob detectors so that range
(Z = f*H/(y_b - y_h), far width fusion), lane assignment, tracking and control stay identical:
  vehicles  -> detect_vehicles()        dict(box, Z_ground, clipped, mc_up)   (ego-lane centre check kept)
  peds      -> detect_peds_occluders()  dict(box, Z, Y)                        (footprint ROI foot check kept)
  occluders -> detect_peds_occluders()  dict(box, Z, Y_in)                     (vehicle beside the bus corridor)
COCO classes used: 0 person; 2 car, 5 bus, 7 truck (vehicles)."""
import os
import numpy as np
import cv2
from .. import config as C
from .objects import lane_roi, fuse_range, _upright_strict, RES_VEH
from .upright import expected_parallax, P_MIN

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS = {"384x640": "yolo11n_384x640.onnx", "192x320": "yolo11n_192x320.onnx"}
PERSON, VEHICLES, TRAFFIC_LIGHT = 0, (2, 5, 7), 9   # COCO ids (9: traffic light, HYBRID det_backend=yolo11n)
BACKENDS = ("blob", "yolo", "yolo11n")    # yolo11n = yolo (R7DL objects) + YOLO traffic-light boxes (HYBRID)
_sess = {}

def _session(size):
    thr = int(os.environ.get("DET_THREADS", str(C.OPTS.get("det_threads", 2))))
    key = (size, thr)
    if key not in _sess:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, thr)
        so.inter_op_num_threads = 1
        s = ort.InferenceSession(os.path.join(ROOT, "models", MODELS[size]), so, providers=["CPUExecutionProvider"])
        _sess[key] = (s, s.get_inputs()[0].name, tuple(s.get_inputs()[0].shape[2:]))
    return _sess[key]

def yolo_raw(img, conf=None, size=None, classes=None):
    """BGR image -> list of (cls, score, (x, y, w, h)) in image pixels. Letterbox (scale + pad), NMS IoU 0.5.
    classes: COCO ids kept (default persons + vehicles; HYBRID adds TRAFFIC_LIGHT)."""
    classes = (PERSON,) + VEHICLES if classes is None else tuple(classes)
    conf = C.OPTS.get("det_conf", 0.25) if conf is None else conf
    s, name, (H, W) = _session(size or C.OPTS.get("det_size", "384x640"))
    h0, w0 = img.shape[:2]
    r = min(H / h0, W / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    px, py = (W - nw) // 2, (H - nh) // 2
    canvas = np.full((H, W, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if r != 1 else img
    x = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = s.run(None, {name: x})[0][0]               # (84, N): cx, cy, w, h, 80 class scores
    cls_s = out[4:]
    cls = cls_s.argmax(0)
    sc = cls_s[cls, np.arange(cls_s.shape[1])]
    keep = (sc >= conf) & np.isin(cls, classes)
    if not keep.any():
        return []
    cx, cy, bw, bh = out[:4, keep]
    boxes = np.stack([(cx - bw / 2 - px) / r, (cy - bh / 2 - py) / r, bw / r, bh / r], 1)
    cls, sc = cls[keep], sc[keep]
    res = []
    for group in ((PERSON,), VEHICLES, (TRAFFIC_LIGHT,)):   # NMS per group (car/bus/truck overlap on one vehicle)
        m = np.isin(cls, group)
        if not m.any():
            continue
        b, c, ss = boxes[m], cls[m], sc[m]
        idx = cv2.dnn.NMSBoxes(b.tolist(), ss.tolist(), conf, 0.5)
        if idx is None or len(idx) == 0:
            continue
        for i in np.asarray(idx).reshape(-1):
            x0, y0, w, h = b[i]
            x0, y0 = max(0.0, x0), max(0.0, y0)
            w, h = min(w, w0 - x0), min(h, h0 - y0)
            if w >= 2 and h >= 2:
                res.append((int(c[i]), float(ss[i]), (int(round(x0)), int(round(y0)), int(round(w)), int(round(h)))))
    return res

def detect_all(img, center, y_h, fs):
    """Returns (vehicle dets, ped dets, occluders) in the blob-detector formats. Defaults center to zeros if missing."""
    if center is None:
        center = np.zeros(3)
    raw = [r for r in yolo_raw_cached(img) if r[0] != TRAFFIC_LIGHT]
    roi = lane_roi(center, y_h, img.shape, 8.4, 8.5, 45.0)       # same pedestrian footprint ROI as the blob path
    vdets, peds, occ = [], [], []
    for c, score, (x, y, w, h) in raw:
        yb = y + h
        r = yb - y_h
        if r < 3:
            continue
        clipped = yb >= C.IMG_H - 1
        if c == PERSON:
            ped_conf = C.OPTS.get("det_conf_ped")
            if ped_conf is not None and score < float(ped_conf):
                continue
            Z = max(1.5, C.F * C.CAM_H / max(r, 3.0))
            if not clipped:
                h_m = h * Z / C.F
                if h_m < 0.65 or h_m > 2.45 or (w / max(h, 1.0)) < 0.16:
                    continue
            Yc = (C.CX - (x + w / 2.0)) * Z / C.F
            lat = Yc - float(np.polyval(center, min(Z, 30.0)))
            in_roi = bool(roi[min(yb, C.IMG_H - 1) - 1: min(yb + 2, C.IMG_H), x: x + w].any())
            keep_ped = (clipped and abs(lat) <= C.CORRIDOR_HALF + 2.0) or (
                not clipped and (in_roi or (Z <= 38.0 and abs(lat) <= 5.5))
            )
            if not keep_ped:
                continue
            peds.append(dict(box=(x, y, w, h), Z=Z, Y=Yc, score=score, clipped=clipped))
            continue
        veh_conf = C.OPTS.get("det_conf_veh")
        if veh_conf is not None and score < float(veh_conf):
            continue
        Z = C.F * C.CAM_H / r
        Yc = (C.CX - (x + w / 2)) * Z / C.F
        Zv = fuse_range(Z, w) if (not clipped and Z > 30.0) else Z
        Zc = 3.5 if clipped else Zv
        lat = (C.CX - (x + w / 2)) * Zc / C.F - np.polyval(center, Zc)
        occ_lat_max = float(C.OPTS.get("occ_lat_max", 6.0))
        occ_z_max = float(C.OPTS.get("occ_z_max", 45.0))
        if abs(lat) <= (1.4 if clipped else 1.0):                 # ego-lane vehicle (wider for close bottom-clipped bumper)
            mc_up = bool(fs is not None and _upright_strict(fs, (x, y, w, h), RES_VEH) and not clipped and
                         expected_parallax(fs.get("ds", 0.0), Zv, h * Zv / C.F) >= P_MIN)
            vdets.append(dict(box=(x, y, w, h), Z_ground=None if clipped else Zv, clipped=clipped, mc_up=mc_up, score=score))
        elif 1.0 < abs(lat) <= occ_lat_max and (clipped or Z < occ_z_max):  # beside ego lane: occluder (lane-frame)
            side_r = lat < 0.0
            Y_in = (C.CX - (x if side_r else x + w)) * Zc / C.F - float(np.polyval(center, Zc))
            occ.append(dict(box=(x, y, w, h), Z=None if clipped else Z, Y_in=Y_in,
                            Y_out=(C.CX - (x + w if side_r else x)) * Zc / C.F, W_b=w * Zc / C.F, inlane=False))
            # HYBRID: Y_out / W_b (outer rear corner, box metric width) as the blob occluders carry them, so that the
            # R7-3 side-vehicle tracker (OPTS cutin, default on) does not KeyError with det_backend yolo / yolo11n
    return vdets, peds, occ


_last = {}


def yolo_raw_cached(img):
    """One YOLO11n pass per frame for objects + traffic lights. The cache holds the image object itself (so its id cannot
    be reused while cached) plus a strided pixel checksum (an in-place rewritten buffer is a new frame)."""
    k = (id(img), img.shape, int(img[::17, ::23].sum()))
    if _last.get("k") != k or _last.get("img") is not img:
        _last.update(k=k, img=img, raw=yolo_raw(img, classes=(PERSON,) + VEHICLES + (TRAFFIC_LIGHT,)))
    return _last["raw"]


def reuse_last(img):
    """HYBRID2 det_every: make the last YOLO raw output the cached result for `img` (no inference). False if none yet."""
    if "raw" not in _last:
        return False
    _last.update(k=(id(img), img.shape, int(img[::17, ::23].sum())), img=img)
    return True


def diagnostic_raw_persons():
    """Return a copied PERSON-only snapshot of the current YOLO cache; never runs inference or mutates the cache."""
    raw = _last.get("raw")
    if raw is None:
        return None
    return [
        {"class_id": int(cls), "confidence": float(score), "box_px": [int(v) for v in box]}
        for cls, score, box in raw if cls == PERSON
    ]


def tl_color(img, box):
    """Lamp colour inside a traffic-light box: the hue class (traffic_light.HUE) with the most bright saturated pixels
    (>= 2), or None."""
    from .traffic_light import HUE, S_MIN, V_MIN
    x, y, w, h = box
    b = img[max(y, 0): y + h, max(x, 0): x + w]
    if b.size == 0:
        return None
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
    bright = (hsv[..., 1] >= S_MIN) & (hsv[..., 2] >= V_MIN)
    cnt = {}
    for col, rngs in HUE.items():
        m = np.zeros_like(bright)
        for a, c in rngs:
            m |= (hsv[..., 0] >= a) & (hsv[..., 0] <= c)
        cnt[col] = int((m & bright).sum())
    col = max(cnt, key=cnt.get)
    return col if cnt[col] >= 2 else None


def tl_boxes(img, y_h=C.CY):
    """All YOLO traffic-light boxes above the horizon: [dict(box, score, color, Z)] (Z from the lamp row like detect_tl)."""
    from .traffic_light import H_LAMP
    out = []
    for c, score, box in yolo_raw_cached(img):
        if c != TRAFFIC_LIGHT:
            continue
        x, y, w, h = box
        yc = y + h / 2.0
        if yc >= y_h - 2:
            continue
        col, p_cls = tl_color(img, box), None
        if C.OPTS.get("light_cls"):                       # HYBRID2 (default off, untrained): crop CNN lamp state
            from . import light_cls
            col, p_cls = light_cls.color(img, box)
        Z = C.F * (H_LAMP.get(col or "yellow") - C.CAM_H) / max(y_h - yc, 0.5)
        out.append(dict(box=box, score=score, color=col, Z=Z, p_cls=p_cls))
    return out


def detect_tl_yolo(img, y_h=C.CY):
    """HYBRID det_backend=yolo11n: same return as perception.traffic_light.detect_tl (dict(color, box, Z) or None): the
    largest YOLO traffic-light box with a lit lamp colour inside the forward corridor."""
    W = img.shape[1]
    lit = []
    for d in tl_boxes(img, y_h):
        if d["color"] is None:
            continue
        if d.get("p_cls") is not None and d["p_cls"] < 0.78:
            continue
        if d.get("score", 1.0) < 0.26:
            continue
        x, y, w, h = d["box"]
        xc = x + w / 2.0
        if h < 12 or w < 4 or (h / max(w, 1.0)) < 1.05 or d["Z"] > 44.0 or not (0.18 * W <= xc <= 0.86 * W):
            continue
        lit.append(d)
    if not lit:
        return None
    d = max(lit, key=lambda d: d["box"][2] * d["box"][3])
    return dict(color=d["color"], box=d["box"], Z=d["Z"], score=d["score"], p_cls=d.get("p_cls"))


_CLS_NAME = {0: "PED", 2: "CAR", 5: "BUS", 7: "TRUCK", 9: "TL"}


def viz_all(img, center=None, y_h=C.CY):
    """All YOLO detections (vehicles, pedestrians, traffic lights) up to long range for HUD visualization only.
    Never modifies control outputs; reuses the cached YOLO pass from yolo_raw_cached(img)."""
    if center is None:
        center = np.zeros(3)
    out = []
    # Vehicles & pedestrians from cached YOLO output
    for c, score, (x, y, w, h) in yolo_raw_cached(img):
        if c == TRAFFIC_LIGHT:
            continue
        yb = y + h
        r = yb - y_h
        if r < 2:
            continue
        clipped = yb >= C.IMG_H - 1
        Z = 3.5 if clipped else min(75.0, C.F * C.CAM_H / max(r, 2.0))
        if c == PERSON:
            if score < 0.30:
                continue
            if not clipped:
                h_m = h * Z / C.F
                if h_m < 0.60 or h_m > 2.55 or (w / max(h, 1.0)) < 0.16:
                    continue
            lat = (C.CX - (x + w / 2.0)) * Z / C.F - float(np.polyval(center, min(Z, 30.0)))
            out.append(dict(kind="ped", cls="PED", box=(x, y, w, h), score=round(score, 2),
                            Z=round(float(Z), 1), lat=round(float(lat), 2)))
        elif c in VEHICLES:
            if score < 0.36:
                continue
            lat = (C.CX - (x + w / 2.0)) * Z / C.F - float(np.polyval(center, min(Z, 30.0)))
            out.append(dict(kind="veh", cls=_CLS_NAME.get(c, "VEH"), box=(x, y, w, h), score=round(score, 2),
                            Z=round(float(Z), 1), lat=round(float(lat), 2), in_lane=abs(lat) <= 1.45))
    # Traffic lights with classified color
    for d in tl_boxes(img, y_h):
        if d["score"] < 0.22:
            continue
        x, y, w, h = d["box"]
        if h < 8 or d["Z"] > 65.0:
            continue
        out.append(dict(kind="tl", cls="TL", box=(x, y, w, h), score=round(float(d["score"]), 2),
                        Z=round(float(d["Z"]), 1), color=d["color"] or "off",
                        p_cls=None if d.get("p_cls") is None else round(float(d["p_cls"]), 2)))
    return out
