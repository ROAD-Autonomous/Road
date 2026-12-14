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
PERSON, VEHICLES, TRAFFIC_LIGHT, PED_LIGHT = 0, (2, 5, 7), 9, 10   # COCO-80 slots (9: vehicle_tl, 10: ped_tl)
BACKENDS = ("blob", "yolo", "yolo11n")    # yolo11n = yolo (R7DL objects) + YOLO traffic-light boxes (HYBRID)
_sess = {}


def has_model(size):
    """Return True if the ONNX file for `size` exists under models/."""
    fn = MODELS.get(size)
    return bool(fn and os.path.isfile(os.path.join(ROOT, "models", fn)))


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
    for group in ((PERSON,), VEHICLES, (TRAFFIC_LIGHT,), (PED_LIGHT,)):   # NMS per group (car/bus/truck overlap; ped_tl independent)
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

def _suppress_wet_reflections(raw):
    """Pure-vision wet-road puddle reflection filter: suppresses low-confidence duplicate boxes
    appearing directly beneath the bottom edge of a confirmed higher-confidence vehicle."""
    if not raw or not C.OPTS.get("wet_refl_supp", True):
        return raw
    vehs = [(sc, box) for c, sc, box in raw if c in VEHICLES and sc >= 0.48]
    if not vehs:
        return raw
    kept = []
    for item in raw:
        c, sc, (x, y, w, h) = item
        if c in (TRAFFIC_LIGHT, PED_LIGHT):
            kept.append(item)
            continue
        is_refl = False
        for vsc, (vx, vy, vw, vh) in vehs:
            if (x, y, w, h) == (vx, vy, vw, vh) and sc == vsc:
                continue
            if sc >= min(0.55, vsc - 0.12):
                continue
            vyb = vy + vh
            if not (vyb - 0.25 * vh <= y <= vyb + 0.25 * vh):
                continue
            if w > 1.08 * vw or h > 0.90 * vh:
                continue
            inter_x = max(0.0, min(x + w, vx + vw) - max(x, vx))
            if inter_x / max(float(w), 1.0) >= 0.55:
                is_refl = True
                break
        if not is_refl:
            kept.append(item)
    return kept


def _is_non_ped_sign_or_pole(img, box, Z, lat, score, clipped, low_vis=False):
    """Pure-vision road-sign / signpost / crosswalk-plaque false-positive filter for YOLO person class.
    Eliminates YIELD/pedestrian-crossing pole signs and distant off-road poles/posters without hurting
    real pedestrian recall (S1/S2/S3 & bus-stop waiting passengers across day, rain, and night)."""
    if clipped or not C.OPTS.get("ped_sign_filter", True):
        return False
    x, y, w, h = box
    ar_wh = w / max(float(h), 1.0)
    if score >= 0.75 and ar_wh >= 0.20:
        return False
    # 1. Thin signposts / lamp posts / parking meters outside the immediate close corridor
    if ar_wh < 0.22 and (abs(lat) > C.CORRIDOR_HALF + 0.45 or Z > 15.0):
        return True
    # 2. Distant low-confidence off-road sign / poster / post clutter (>32m outside corridor)
    if Z > 32.0 and abs(lat) > C.CORRIDOR_HALF + 0.65 and score < 0.50:
        return True
    # 3. Daytime road-sign plaque (neon-green crosswalk/YIELD sign or uniform vivid traffic-sign paint)
    if (
        (not low_vis)
        and abs(lat) > C.CORRIDOR_HALF + 0.25
        and score < 0.70
        and img is not None
        and getattr(img, "ndim", 0) == 3
        and h >= 12
        and w >= 5
    ):
        H, W = img.shape[:2]
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(W, int(x + w)), min(H, int(y + h))
        crop = img[y1:y2, x1:x2]
        if crop.size > 0 and crop.shape[0] >= 10 and crop.shape[1] >= 4:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            vh, vs, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            # Bright lime/neon-green crosswalk/YIELD pole plaque (e.g. Town10HD corner YIELD-PED sign)
            green_plaque = float(((vh >= 36) & (vh <= 86) & (vs >= 95) & (vv >= 85)).mean())
            if green_plaque > 0.20 and score < 0.65:
                return True
            # Solid high-saturation traffic-sign red/yellow/blue plaque filling >50% of the box
            sign_hue = (vh <= 12) | (vh >= 165) | ((vh >= 18) & (vh <= 35)) | ((vh >= 95) & (vh <= 130))
            sign_frac = float((sign_hue & (vs >= 145) & (vv >= 110)).mean())
            if sign_frac > 0.50 and score < 0.68:
                return True
    return False


def detect_all(img, center, y_h, fs):
    """Returns (vehicle dets, ped dets, occluders) in the blob-detector formats. Defaults center to zeros if missing."""
    if center is None:
        center = np.zeros(3)
    fsd = bool(C.OPTS.get("fsd_smooth"))
    low_vis = False
    if fsd and img is not None and getattr(img, "ndim", 0) == 3 and img.shape[0] >= 32 and img.shape[1] >= 32:
        sub = img[int(0.28 * img.shape[0]):int(0.95 * img.shape[0]):16, ::24]
        if sub.size > 0:
            g = 0.114 * sub[..., 0].astype(np.float32) + 0.587 * sub[..., 1].astype(np.float32) + 0.299 * sub[..., 2].astype(np.float32)
            low_vis = (float(np.median(g)) < 80.0) or (float(np.std(g)) < 33.0)
    raw = [r for r in _suppress_wet_reflections(yolo_raw_cached(img)) if r[0] not in (TRAFFIC_LIGHT, PED_LIGHT)]
    roi = lane_roi(center, y_h, img.shape, 8.4, 8.5, 45.0)       # same pedestrian footprint ROI as the blob path
    vdets, peds, occ = [], [], []
    for c, score, (x, y, w, h) in raw:
        yb = y + h
        r = yb - y_h
        if r < 3:
            continue
        clipped = yb >= C.IMG_H - 1
        if c == PERSON:
            Z = max(1.5, C.F * C.CAM_H / max(r, 3.0))
            Yc = (C.CX - (x + w / 2.0)) * Z / C.F
            lat = Yc - float(np.polyval(center, min(Z, 30.0)))
            ped_conf = C.OPTS.get("det_conf_ped")
            if ped_conf is not None:
                eff_ped_conf = (
                    min(float(ped_conf), 0.25)
                    if (fsd and low_vis and Z <= 16.5 and abs(lat) <= C.CORRIDOR_HALF + 0.65)
                    else float(ped_conf)
                )
                if score < eff_ped_conf:
                    continue
            if not clipped:
                h_m = h * Z / C.F
                if h_m < 0.65 or h_m > 2.45 or (w / max(h, 1.0)) < 0.16:
                    continue
                if _is_non_ped_sign_or_pole(img, (x, y, w, h), Z, lat, score, clipped, low_vis=low_vis):
                    continue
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
        ego_lat_lim = (1.50 if clipped else 1.32) if fsd else (1.4 if clipped else 1.0)
        if abs(lat) <= ego_lat_lim:                 # ego-lane vehicle (captures curved/off-center lead & close bumper)
            mc_up = bool(fs is not None and _upright_strict(fs, (x, y, w, h), RES_VEH) and not clipped and
                         expected_parallax(fs.get("ds", 0.0), Zv, h * Zv / C.F) >= P_MIN)
            vdets.append(dict(box=(x, y, w, h), Z_ground=None if clipped else Zv, clipped=clipped, mc_up=mc_up, score=score))
        elif ego_lat_lim < abs(lat) <= occ_lat_max and (clipped or Z < occ_z_max):  # beside ego lane: occluder (lane-frame)
            side_r = lat < 0.0
            Y_in = (C.CX - (x if side_r else x + w)) * Zc / C.F - float(np.polyval(center, Zc))
            occ.append(dict(box=(x, y, w, h), Z=None if clipped else Z, Y_in=Y_in,
                            Y_out=(C.CX - (x + w if side_r else x)) * Zc / C.F, W_b=w * Zc / C.F, inlane=False))
            # HYBRID: Y_out / W_b (outer rear corner, box metric width) as the blob occluders carry them, so that the
            # R7-3 side-vehicle tracker (OPTS cutin, default on) does not KeyError with det_backend yolo / yolo11n
    return vdets, peds, occ


_last = {}


def yolo_raw_cached(img):
    """One YOLO11n pass per frame for objects + vehicle/pedestrian traffic lights. The cache holds the image object
    itself (so its id cannot be reused while cached) plus a strided pixel checksum."""
    k = (id(img), img.shape, int(img[::17, ::23].sum()))
    if _last.get("k") != k or _last.get("img") is not img:
        _last.update(k=k, img=img, raw=yolo_raw(img, classes=(PERSON,) + VEHICLES + (TRAFFIC_LIGHT, PED_LIGHT)))
    return _last["raw"]


def reuse_last(img):
    """HYBRID2 det_every: make the last YOLO raw output the cached result for `img` (no inference). False if none yet."""
    if "raw" not in _last:
        return False
    _last.update(k=(id(img), img.shape, int(img[::17, ::23].sum())), img=img)
    return True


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


_last_tl_boxes = {}
_last_ped_tl_boxes = {}
_fovea_auto_cache = {}


def _fullframe_has_far_tl():
    """Check once whether deployed yolo11n_384x640.json reports CARLA-finetuned far-TL recall (>= 0.50)."""
    jp = os.path.join(ROOT, "models", os.path.splitext(MODELS["384x640"])[0] + ".json")
    try:
        mt = os.path.getmtime(jp) if os.path.isfile(jp) else None
    except OSError:
        mt = None
    if _fovea_auto_cache.get("path") == jp and _fovea_auto_cache.get("mtime") == mt:
        return _fovea_auto_cache["ok"]
    ok = False
    if mt is not None:
        try:
            import json
            meta = json.load(open(jp, encoding="utf-8"))
            far = meta.get("metrics", {}).get("all", {}).get("tl_far_6_12px", {})
            ok = float(far.get("rec", 0.0)) >= 0.50
        except Exception:
            ok = False
    _fovea_auto_cache.update(path=jp, mtime=mt, ok=ok)
    return ok


def tl_boxes(img, y_h=C.CY):
    """All YOLO traffic-light boxes above the horizon: [dict(box, score, color, Z)] (Z from the lamp row like detect_tl).
    Cached per raw YOLO frame so detect_tl_yolo and viz_all share light_cls results with zero duplicate CNN work."""
    from .traffic_light import H_LAMP
    raw = yolo_raw_cached(img)
    use_cls = bool(C.OPTS.get("light_cls"))
    ck = (id(raw), id(img), round(float(y_h), 1), use_cls)
    if _last_tl_boxes.get("k") == ck:
        return _last_tl_boxes["out"]
    out = []
    for c, score, box in raw:
        if c != TRAFFIC_LIGHT:
            continue
        x, y, w, h = box
        yc = y + h / 2.0
        if yc >= y_h - 4:
            continue
        col, p_cls = (None, None)
        if use_cls:                                       # HYBRID2: crop CNN lamp state
            from . import light_cls
            col, p_cls = light_cls.color(img, box)
        else:
            col = tl_color(img, box)
        if use_cls:
            # Whole-housing overhead 3-lamp VEH_TL box center sits at the middle lamp (~5.15 m, housing height ~1.19 m),
            # NOT the top red lamp (5.50 m) or taller sidewalk pole housing (1.45 m); exact pinhole depth eliminates
            # +5..6 m far-gantry range overestimate on night/rain stop approaches (e.g. tl_id=16).
            Z_row = C.F * (5.15 - C.CAM_H) / max(y_h - yc, 0.5)
            Z_box = C.F * 1.19 / max(float(h), 1.0)
            Z = min(Z_row, Z_box) if Z_row > 45.0 else max(min(Z_row, Z_box), 0.72 * Z_row)
        else:
            Z = C.F * (H_LAMP.get(col or "yellow") - C.CAM_H) / max(y_h - yc, 0.5)
        out.append(dict(box=box, score=score, color=col, Z=Z, p_cls=p_cls))
    _last_tl_boxes.update(k=ck, out=out)
    return out


def ped_tl_boxes(img, y_h=C.CY):
    """All YOLO class-10 crosswalk pedestrian-signal boxes at eye-level around the horizon:
    [dict(box, score, color, Z, p_cls)]. Completely separated from class-9 overhead vehicle signals;
    unlit static crosswalk meshes yield color=None (treated as unknown -> mandatory 3.0s RTOR pause)."""
    if not C.OPTS.get("ped_tl", True):
        return []
    raw = yolo_raw_cached(img)
    use_cls = bool(C.OPTS.get("light_cls"))
    ck = (id(raw), id(img), round(float(y_h), 1), use_cls)
    if _last_ped_tl_boxes.get("k") == ck:
        return _last_ped_tl_boxes["out"]
    H, W = img.shape[:2]
    out = []
    for c, score, box in raw:
        if c != PED_LIGHT:
            continue
        x, y, w, h = box
        xc, yc = x + w / 2.0, y + h / 2.0
        ar = h / max(float(w), 1.0)
        # Eye-level 2-icon crosswalk box near horizon (Town10HD z=2.89m -> yc~181px, w/h~0.67-1.68)
        if not (5 <= h <= 70 and 4 <= w <= 70 and 0.45 <= ar <= 2.4):
            continue
        if not (y_h - 36 <= yc <= y_h + 44 and 0.05 * W <= xc <= 0.96 * W):
            continue
        col, p_cls = (None, None)
        if use_cls:
            from . import light_cls
            col, p_cls = light_cls.color(img, box)
            if p_cls is not None and p_cls < 0.78:
                col = None
        else:
            col = tl_color(img, box)
        if col not in ("red", "green"):
            col = None
        Z = float(np.clip(C.F * 0.55 / max(float(h), 1.0), 3.0, 55.0))
        out.append(dict(box=box, score=score, color=col, Z=Z, p_cls=p_cls))
    _last_ped_tl_boxes.update(k=ck, out=out)
    return out


def detect_ped_tl_yolo(img, y_h=C.CY):
    """Return the nearest valid YOLO class-10 crosswalk pedestrian signal (dict(color, box, Z, score, p_cls)) or None.
    Prefers lit red/green signals when multiple boxes are present; returns color=None when unlit/off."""
    cands = [d for d in ped_tl_boxes(img, y_h) if float(d.get("score", 0.0)) >= 0.25 and float(d.get("Z", 99.0)) <= 45.0]
    if not cands:
        return None
    lit = [d for d in cands if d["color"] in ("red", "green")]
    d = min(lit, key=lambda q: float(q["Z"])) if lit else min(cands, key=lambda q: float(q["Z"]))
    return dict(color=d["color"], box=d["box"], Z=d["Z"], score=d["score"], p_cls=d.get("p_cls"))


def _is_valid_tl_housing(img, box, color):
    """Pure-vision vertical 3-lamp vehicle-TL housing invariant (Day / Rain / Night).
    Rejects solid-red signs, YIELD/Getty banners, red brick walls, and featureless bright billboards/streetlamps
    while remaining fully invariant to dark night housings and wet-lens red/yellow lamp halos."""
    H, W = img.shape[:2]
    x, y, w, h = box
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(W, int(x + w)), min(H, int(y + h))
    crop = img[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 3:
        return False
    ch, cw = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    vh = hsv[..., 0]
    vs = hsv[..., 1]
    vv = hsv[..., 2]
    if color == "red":
        rm = ((vh <= 14) | (vh >= 165)) & (vs >= 75) & (vv >= 90)
        # Solid-red signs / banners / red brick walls cover >50% of the box; a 3-lamp signal has one circular lens
        if float(rm.mean()) > 0.50:
            return False
        if ch >= 14:
            # In a genuine vertical 3-lamp red vehicle TL, the red lamp sits in the upper half and the lower third
            # holds the dark unlit green lens/visor (true even under night bloom or wet-lens halo).
            top_rm = float(rm[:max(1, int(0.55 * ch)), :].mean())
            bot_rm = float(rm[int(0.68 * ch):, :].mean())
            if bot_rm > 0.40 or (bot_rm >= 0.28 and bot_rm >= top_rm):
                return False
    if ch >= 14 and cw >= 7:
        # Genuine TL housings contain dark casing/unlit-lens pixels (even higher fraction at night!);
        # featureless bright billboards / streetlamp glare blobs have almost no dark housing pixels.
        dark_frac = float((vv < 135).mean())
        hi_bright = float((vv >= 195).mean())
        if color == "yellow" and dark_frac < 0.12 and hi_bright > 0.65:
            return False
        if color == "red" and dark_frac < 0.08 and hi_bright > 0.70:
            return False
    return True


def _tl_in_vehicle_box(box, veh_boxes):
    """Reject brake/marker lights whose center lies strictly inside a confirmed high-conf vehicle box."""
    if not veh_boxes:
        return False
    x, y, w, h = box
    xc, yc = x + 0.5 * w, y + 0.5 * h
    for vx, vy, vw, vh in veh_boxes:
        if vx + 2 <= xc <= vx + vw - 2 and vy + 2 <= yc <= vy + vh - 2:
            return True
    return False


_last_tl_zoom = {}


def _tl_fovea_boxes(img, y_h):
    """Foveated 2.0x central-horizon traffic-light pass ([114:210, 240:400] -> 192x320, ~12 ms).
    Recovers 6-12 px far-side 4-lane intersection signals (35-65 m ahead) when full-frame YOLO11n misses.
    OPTS['tl_fovea']: True = force on, False = off, 'auto' = skip when fine-tuned 384x640 already has >=50% far-TL recall."""
    fov_opt = C.OPTS.get("tl_fovea", "auto")
    if fov_opt == "auto":
        fov_on = not _fullframe_has_far_tl()
    else:
        fov_on = bool(fov_opt)
    if not (fov_on and C.OPTS.get("light_cls") and C.OPTS.get("fsd_smooth")):
        return []
    if not has_model("192x320"):
        return []
    H, W = img.shape[:2]
    if H != 360 or W != 640:
        return []
    raw_id = id(_last.get("raw")) if "raw" in _last else None
    if raw_id is not None and _last_tl_zoom.get("raw_id") == raw_id:
        return _last_tl_zoom["out"]
    # Run fovea every 2nd fresh YOLO pass (~5 Hz at det_every=2 -> ~3 ms amortized/tick, keeps >=20 FPS)
    # and reuse the last fovea output on the interleaved YOLO pass so temporal history stays continuous.
    n_pass = int(_last_tl_zoom.get("n_pass", 0)) + 1
    if raw_id is not None and (n_pass % 2 == 0) and "out" in _last_tl_zoom:
        _last_tl_zoom.update(raw_id=raw_id, n_pass=n_pass)
        return _last_tl_zoom["out"]
    x0, y0, x1, y1 = 240, 114, 400, 210
    raw_z = yolo_raw(img[y0:y1, x0:x1], conf=0.22, size="192x320", classes=(TRAFFIC_LIGHT,))
    from .traffic_light import H_LAMP
    from . import light_cls
    out = []
    for c, score, (bx, by, bw, bh) in raw_z:
        if c != TRAFFIC_LIGHT:
            continue
        box = (int(bx + x0), int(by + y0), int(bw), int(bh))
        x, y, w, h = box
        yc = y + h / 2.0
        if yc >= y_h:
            continue
        col, p_cls = light_cls.color(img, box)
        Z_row = C.F * (5.15 - C.CAM_H) / max(y_h - yc, 0.5)
        Z_box = C.F * 1.19 / max(float(h), 1.0)
        Z = min(Z_row, Z_box) if Z_row > 45.0 else max(min(Z_row, Z_box), 0.72 * Z_row)
        out.append(dict(box=box, score=score, color=col, Z=Z, p_cls=p_cls, fovea=True))
    if raw_id is not None:
        _last_tl_zoom.update(raw_id=raw_id, out=out, n_pass=n_pass)
    return out


def _filter_lit_tls(boxes, img, y_h, min_score=0.20, already_active=False, veh_boxes=()):
    """Filter candidate YOLO traffic lights to strict vertical 3-lamp vehicle signals in the ego corridor.
    Initial lock uses strict [0.22W, 0.80W] to reject side-street/sidewalk signals; once actively tracking a
    red/yellow light (already_active=True), widens to [0.16W, 0.90W] so near-side right poles (e.g. tl_id=22)
    stay tracked cleanly to the stop line and release immediately on green."""
    H, W = img.shape[:2]
    x_lo, x_hi_base = (0.16 * W, 0.90 * W) if already_active else (0.22 * W, 0.80 * W)
    carla_far = _fullframe_has_far_tl()
    lit = []
    for d in boxes:
        if d["color"] is None:
            continue
        sc = float(d.get("score", 1.0))
        p_cls = d.get("p_cls")
        col = d["color"]
        if sc < min_score:
            continue
        min_p = 0.80 if col in ("red", "yellow") else 0.72
        if p_cls is not None and p_cls < min_p:
            continue
        x, y, w, h = d["box"]
        xc, yc = x + w / 2.0, y + h / 2.0
        ar = h / max(w, 1.0)
        # Strict overhead vertical 3-lamp vehicle-TL geometry (rejects eye-level square ped_tl & low pole boxes)
        min_w = 3 if (sc >= 0.45 and (p_cls is None or p_cls >= 0.85)) else 4
        if h < 8 or h > 115 or w < min_w or w > 55 or not (1.25 <= ar <= 4.5) or yc >= y_h - 4:
            continue
        # Reject top-edge-clipped gantry housings directly overhead (y<=1 when large/very close) so a bus already
        # underneath a gantry can never stay locked on a cropped top lens (fixes tl_id=23 under-gantry stuck hold).
        if y <= 1 and (h >= 48 or d["Z"] < 7.5):
            continue
        if C.OPTS.get("light_cls") and (y + h) > (y_h + 6):
            continue
        # Initial lock stays strict [0.22W, 0.80W]; for CARLA ego-lane-trained YOLO with ultra-high confidence
        # (sc>=0.80, p_cls>=0.95), allow right-curb post-turn acquisition up to 0.87W (fixes tl_id=9 at s=710m).
        x_hi = x_hi_base
        if (not already_active) and carla_far and sc >= 0.80 and (p_cls is not None and p_cls >= 0.95):
            x_hi = 0.87 * W
        if d["Z"] > 65.0 or not (x_lo <= xc <= x_hi):
            continue
        if _tl_in_vehicle_box(d["box"], veh_boxes):
            continue
        if C.OPTS.get("light_cls") and not _is_valid_tl_housing(img, d["box"], col):
            continue
        lit.append(d)
    return lit


def detect_tl_yolo(img, y_h=C.CY, already_active=False):
    """HYBRID det_backend=yolo11n: same return as perception.traffic_light.detect_tl (dict(color, box, Z) or None).
    Strictly YOLO-detected, light_cls-verified, vertical vehicle traffic lights ONLY (full-frame + optional 2.0x
    foveated far-horizon fallback; zero HSV non-YOLO guessing, zero peripheral cross-street/sidewalk signals)."""
    veh_boxes = [box for c, sc, box in yolo_raw_cached(img) if c in VEHICLES and sc >= 0.45]
    lit = _filter_lit_tls(tl_boxes(img, y_h), img, y_h, min_score=0.20, already_active=already_active, veh_boxes=veh_boxes)
    if not lit:
        lit = _filter_lit_tls(_tl_fovea_boxes(img, y_h), img, y_h, min_score=0.22, already_active=already_active, veh_boxes=veh_boxes)
    if not lit:
        return None
    near_green = [d for d in lit if d["color"] == "green" and float(d["Z"]) <= 48.0 and float(d.get("p_cls") or 1.0) >= 0.78]
    near_red = [d for d in lit if d["color"] in ("red", "yellow") and float(d["Z"]) <= 48.0]
    if near_green and not near_red:
        d = min(near_green, key=lambda x: float(x["Z"]))
    else:
        d = min(lit, key=lambda x: float(x["Z"]))
    return dict(color=d["color"], box=d["box"], Z=d["Z"], score=d["score"], p_cls=d.get("p_cls"))


_CLS_NAME = {0: "PED", 2: "CAR", 5: "BUS", 7: "TRUCK", 9: "VEH_TL", 10: "PED_TL"}


def viz_all(img, center=None, y_h=C.CY):
    """All YOLO detections (vehicles, pedestrians, vehicle TLs, pedestrian TLs) for HUD visualization only.
    Never modifies control outputs; reuses the cached YOLO pass from yolo_raw_cached(img)."""
    if center is None:
        center = np.zeros(3)
    fsd = bool(C.OPTS.get("fsd_smooth"))
    low_vis = False
    if fsd and img is not None and getattr(img, "ndim", 0) == 3 and img.shape[0] >= 32 and img.shape[1] >= 32:
        sub = img[int(0.28 * img.shape[0]):int(0.95 * img.shape[0]):16, ::24]
        if sub.size > 0:
            g = 0.114 * sub[..., 0].astype(np.float32) + 0.587 * sub[..., 1].astype(np.float32) + 0.299 * sub[..., 2].astype(np.float32)
            low_vis = (float(np.median(g)) < 80.0) or (float(np.std(g)) < 33.0)
    out = []
    # Vehicles & pedestrians from cached YOLO output (with wet-reflection & sign-as-person FP suppression applied)
    ped_conf_opt = C.OPTS.get("det_conf_ped")
    ped_conf_base = float(ped_conf_opt) if ped_conf_opt is not None else 0.35
    for c, score, (x, y, w, h) in _suppress_wet_reflections(yolo_raw_cached(img)):
        if c in (TRAFFIC_LIGHT, PED_LIGHT):
            continue
        yb = y + h
        r = yb - y_h
        if r < 2:
            continue
        clipped = yb >= C.IMG_H - 1
        Z = 3.5 if clipped else min(75.0, C.F * C.CAM_H / max(r, 2.0))
        if c == PERSON:
            lat = (C.CX - (x + w / 2.0)) * Z / C.F - float(np.polyval(center, min(Z, 30.0)))
            eff_ped_conf = (
                min(ped_conf_base, 0.25)
                if (fsd and low_vis and Z <= 16.5 and abs(lat) <= C.CORRIDOR_HALF + 0.65)
                else ped_conf_base
            )
            if score < eff_ped_conf:
                continue
            if not clipped:
                h_m = h * Z / C.F
                if h_m < 0.60 or h_m > 2.55 or (w / max(h, 1.0)) < 0.16:
                    continue
                if Z > 15.0 and abs(lat) > 6.5:
                    continue
                if _is_non_ped_sign_or_pole(img, (x, y, w, h), Z, lat, score, clipped, low_vis=low_vis):
                    continue
            out.append(dict(kind="ped", cls="PED", box=(x, y, w, h), score=round(score, 2),
                            Z=round(float(Z), 1), lat=round(float(lat), 2)))
        elif c in VEHICLES:
            if score < 0.36:
                continue
            lat = (C.CX - (x + w / 2.0)) * Z / C.F - float(np.polyval(center, min(Z, 30.0)))
            out.append(dict(kind="veh", cls=_CLS_NAME.get(c, "VEH"), box=(x, y, w, h), score=round(score, 2),
                            Z=round(float(Z), 1), lat=round(float(lat), 2), in_lane=abs(lat) <= 1.45))
    # Overhead vehicle traffic lights (class 9)
    seen_tl = []
    tl_all = list(tl_boxes(img, y_h))
    if "raw" in _last and _last_tl_zoom.get("raw_id") == id(_last["raw"]):
        tl_all.extend(_last_tl_zoom.get("out") or [])
    for d in tl_all:
        if d["score"] < 0.22:
            continue
        x, y, w, h = d["box"]
        yc = y + h / 2.0
        if h < 8 or w < 4 or not (1.25 <= h / max(w, 1.0) <= 4.5) or yc >= y_h - 4 or d["Z"] > 65.0:
            continue
        if C.OPTS.get("light_cls") and (y + h) > (y_h + 6):
            continue
        if any(abs(x - sx) < 10 and abs(y - sy) < 10 for sx, sy in seen_tl):
            continue
        seen_tl.append((x, y))
        col_v = d["color"] if (d["color"] and _is_valid_tl_housing(img, d["box"], d["color"])) else "off"
        out.append(dict(kind="tl", cls="VEH_TL", box=(x, y, w, h), score=round(float(d["score"]), 2),
                        Z=round(float(d["Z"]), 1), color=col_v,
                        p_cls=None if d.get("p_cls") is None else round(float(d["p_cls"]), 2)))
    # Crosswalk pedestrian signals (class 10)
    seen_ptl = []
    for d in ped_tl_boxes(img, y_h):
        if d["score"] < 0.25 or d["Z"] > 45.0:
            continue
        x, y, w, h = d["box"]
        if any(abs(x - sx) < 10 and abs(y - sy) < 10 for sx, sy in seen_ptl):
            continue
        seen_ptl.append((x, y))
        out.append(dict(kind="ped_tl", cls="PED_TL", box=(x, y, w, h), score=round(float(d["score"]), 2),
                        Z=round(float(d["Z"]), 1), color=d["color"] or "off",
                        p_cls=None if d.get("p_cls") is None else round(float(d["p_cls"]), 2)))
    return out
