"""Obstacle detection without learning, on a road free-space mask (non-road blobs).
Vehicles (ego lane): size consistency + underbody shadow + symmetry. Pedestrians: tall thin upright blobs (h/w > 1.5).
Occluders: large upright blobs beside the bus corridor (parked vehicles)."""
import numpy as np
import cv2
from .. import config as C
from .distance import ground_to_pixel
from .lane import marking_masks
from .upright import residual_score, expected_parallax, P_MIN

# residual score thresholds (px of parallax/motion band per perimeter px), calibrated once on S3/S1/lane_keep noise-on:
# true occluder p20 1.09, false p95 0.84-1.07; true ped p20 1.7, false p95 <= 0.76; moving lead p05 1.65, false p95 <= 0.49
RES_VEH, RES_PED, RES_OCC = 0.8, 0.8, 1.0

HALF_W = 1.6
CAR_W = (1.0, 2.8)
CAR_H_MIN = 0.8

def lane_roi(center, y_h, shape, left, right, x_far=60.0):
    Xs = np.linspace(5.3, x_far, 30)
    shift = y_h - C.CY
    lp = [ground_to_pixel(X, np.polyval(center, X) + left) for X in Xs]
    rp = [ground_to_pixel(X, np.polyval(center, X) - right) for X in Xs[::-1]]
    poly = np.array([(u, v + shift) for u, v in lp + rp], np.float32)
    roi = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(roi, [np.round(poly).astype(np.int32)], 1)
    return roi.astype(bool)

def stopbox_mask(img):
    """Blue painted bus-stop box on the road: HSV hue 100-130, S>60, below the horizon, and *flat*: interpreted as
    ground, its metric width is >= 2.3 m and the same at its top and bottom rows (ratio < 1.3). An upright blue object
    (car rear, jeans) maps to a ground width that grows toward the horizon, so it is not removed."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 0] >= 100) & (hsv[..., 0] <= 130) & (hsv[..., 1] > 60) & (hsv[..., 2] > 50)).astype(np.uint8)
    m[: int(C.CY) + 2] = 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 150 or h < 6:
            continue
        def wm(row):
            return (lab[row] == i).sum() * C.F * C.CAM_H / max(row - C.CY, 1) / C.F
        wb, wt = wm(y + h - 2), wm(y + 2)
        if wb >= 2.3 and max(wb, wt) / max(min(wb, wt), 1e-3) < 1.3:
            keep.append(i)
    if not keep:
        return np.zeros(img.shape[:2], bool)
    return cv2.dilate(np.isin(lab, keep).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)

def free_space(img, center, y_h):
    """Shared per-frame road model: non-road pixel mask (|dL|>28 or |dS|>45 vs. ego-lane median).
    Options (C.OPTS): stop-box exclusion, R3 tree-shadow row filter, marking dilation. Shadows: rejected later by mc."""
    o = C.OPTS
    white, yellow, l, _, hls = marking_masks(img)                 # cached per frame (shared with the lane stage)
    s = hls[..., 2].astype(np.float32)
    lane = lane_roi(center, y_h, img.shape, HALF_W, HALF_W)
    road = lane & ~white & ~yellow
    box = stopbox_mask(img) if o["stopbox_excl"] else None
    if box is not None:                               # R4: the blue box must not become the road reference colour
        road &= ~box
    if road.sum() < 200:
        return None
    l_ref, s_ref = np.median(l[road]), np.median(s[road])
    marks = white | yellow
    if C.OPTS["sidewalk_roi"]:                        # R4: anti-aliased / blurred marking fringes (hue kept, saturation and
                                                      # top-hat halved) are paint too; they otherwise form thin upright strips
        marks |= ((hls[..., 0] > 15) & (hls[..., 0] < 35) & (hls[..., 2] > 50)) | ((_tophat(l) > 15) & (s < 70))
    if o["dilate_marks"]:
        marks = cv2.dilate(marks.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)   # incl. anti-aliased fringes
    diff = ((np.abs(l - l_ref) > 28) | (np.abs(s - s_ref) > 45)) & ~marks
    if box is not None:
        diff &= ~box
    if o["row_filter"]:
        wide = lane_roi(center, y_h, img.shape, 3.2, 3.2)
        frac = (wide & diff).sum(1) / np.maximum(wide.sum(1), 1)
        diff[frac > 0.8] = False                      # a car covers <= 0.56 of the wide ROI; tree shadows cover all
    return dict(diff=diff, lane=lane, l=l, l_ref=l_ref, sdiff=np.abs(s - s_ref) > 45, marks=marks, box=box)

def add_profile_fg(fs, fg):
    """Pedestrian/occluder foreground from the lateral background profile, with the same marking/stop-box cleanup."""
    fg = fg & ~fs["marks"]
    if fs["box"] is not None:
        fg &= ~fs["box"]
    fs["fg"] = fg

def _tophat(l):
    return l - cv2.blur(l, (41, 1))

def _lit_ok(fs, x, y, w, h):
    if not C.OPTS["lit"]:
        return True
    body = fs["diff"][y: y + h, x: x + w]
    lit = (fs["l"][y: y + h, x: x + w] > 1.1 * fs["l_ref"]) | fs["sdiff"][y: y + h, x: x + w]
    return (lit & body).sum() >= 0.3 * body.sum()       # all-dark colourless blob = shadow/stain (limit: black cars)

def _upright_ok(fs, box, thr, Z):
    """Motion-compensated ground residual (perception/upright.py). Undecided (no baseline, or expected static parallax
    < P_MIN px, i.e. far away) -> accept. Decided-flat boxes are recorded in fs['flat'] so trackers drop matching tracks."""
    if not C.OPTS["mc"] or fs.get("res") is None or Z is None:
        return True
    if expected_parallax(fs["ds"], Z, box[3] * Z / C.F) < P_MIN:
        return True
    if residual_score(fs["res"], box) >= thr:
        return True
    fs.setdefault("flat", []).append(dict(box=tuple(int(v) for v in box), Z=Z, Y=(C.CX - (box[0] + box[2] / 2)) * Z / C.F))
    return False

def _upright_strict(fs, box, thr):
    """R6: positive motion-compensated residual evidence only (a shadow-band edge has none; 'undecided' = reject)."""
    return fs.get("res") is not None and residual_score(fs["res"], box) >= thr

def _blobs(mask, min_area, open_=True, labels=False):
    k = 5 if open_ else 3
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    if open_:                                          # opening would erase 1-2 px pedestrian legs at range
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    out = [stats[i] for i in range(1, n) if stats[i][4] >= min_area]
    return (out, lab, [i for i in range(1, n) if stats[i][4] >= min_area]) if labels else out

def _split_inner(lab, i, x, y, w, h, inner_left, max_cols):
    """Ground-contact discontinuity: the bottom row per column jumps where two objects at different depths touch
    (pedestrian stepping out beside a parked van). Returns candidate corridor-side segments, one per jump."""
    sub = lab[y: y + h, x: x + w] == i
    has = sub.any(0)
    bottom = np.where(has, h - 1 - np.argmax(sub[::-1], 0), -1)
    cols = range(1, min(max_cols, w - 1)) if inner_left else range(w - 2, max(w - 1 - max_cols, 0), -1)
    last, out = (0 if inner_left else w - 1), []
    for c in cols:
        if not has[c]:
            continue
        prev, last = last, c
        if has[prev] and abs(int(bottom[c]) - int(bottom[prev])) > max(4, 0.15 * h):
            a, b = (0, prev + 1) if inner_left else (prev, w)
            m = sub[:, a:b]
            rows = np.nonzero(m.any(1))[0]
            if len(rows):
                out.append((x + a, y + rows[0], b - a, rows[-1] - rows[0] + 1, int(m.sum())))
    return out

def _split_protrusions(lab, i, x, y, w, h, rise_px=10):
    """R5: upright object standing on a flat ground blob (pedestrian whose feet touch a cast-shadow band, S1/S3 noise ON).
    The band has a near-constant top row (median over its columns); columns rising >= rise_px above it are the object.
    Candidate box = each such column run, from its top down to the band top (= ground contact)."""
    sub = lab[y: y + h, x: x + w] == i
    has = sub.any(0)
    if has.sum() < 20:
        return []
    top = np.where(has, np.argmax(sub, 0), h)
    band_top = int(np.median(top[has]))
    rise = np.convolve((top <= band_top - rise_px).astype(np.uint8), np.ones(3, np.uint8), "same") > 0   # bridge 1-col gaps
    out, c = [], 0
    while c < w:
        if not rise[c]:
            c += 1
            continue
        a = c
        while c < w and rise[c]:
            c += 1
        t0 = int(top[a:c].min())
        if c - a >= 2 and band_top - t0 >= rise_px:
            out.append((x + a, y + t0, c - a, band_top - t0, int(sub[t0:band_top, a:c].sum())))
    return out

def fuse_range(Z_g, w_px):
    """Inverse-variance fusion of ground-plane range and car-width-prior range.
    sigma_g = Z^2/(f H) * sigma_yb ; sigma_w = Z_w * sqrt((sW/W)^2 + (1px/w)^2)."""
    Z_w = C.F * C.CAR_W_PRIOR / w_px
    sg = Z_g * Z_g / (C.F * C.CAM_H) * C.YB_SIGMA_PX
    sw = Z_w * np.hypot(C.CAR_W_SIGMA / C.CAR_W_PRIOR, 1.0 / w_px)
    return (Z_g / sg ** 2 + Z_w / sw ** 2) / (1 / sg ** 2 + 1 / sw ** 2)

def _iou(a, b):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx)); ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    u = aw * ah + bw * bh - iw * ih
    return iw * ih / u if u > 0 else 0.0

def detect_vehicles(img, center, y_h, fs=None, fuse=True):
    if center is None:
        return []
    fs = fs if fs is not None else free_space(img, center, y_h)
    if fs is None:
        return []
    l, l_ref = fs["l"], fs["l_ref"]
    dets = []
    for x, y, w, h, area in _blobs(fs["lane"] & fs["diff"], 25):
        yb = y + h
        r = yb - y_h
        if r < 3:
            continue
        clipped = yb >= C.IMG_H - 1
        Z = C.F * C.CAM_H / r
        if not clipped:
            if not (CAR_W[0] <= w * Z / C.F <= CAR_W[1] and h * Z / C.F >= CAR_H_MIN):
                continue
            band = l[yb - max(2, h // 6): yb, x: x + w]
            if (band < 0.6 * l_ref).mean() < 0.25:
                continue
            if fuse and Z > 30.0:
                Z = fuse_range(Z, w)                     # far: ground range is pitch-sensitive -> fuse with width prior
        elif h < 40 or w < 60:
            continue
        # R7-5: veh_mc=False -> a det on an established vehicle track (fs["veh_keep"], >= 10 hits) skips the mc flat gate: with the
        # wide pitch search a decelerating lead keeps too little residual and was dropped as 'flat'. New vehicles still need mc.
        keep = not C.OPTS["veh_mc"] and any(_iou((x, y, w, h), b) >= 0.3 for b in fs.get("veh_keep", ()))
        if not _lit_ok(fs, x, y, w, h) or (not keep and not _upright_ok(fs, (x, y, w, h), RES_VEH, None if clipped else Z)):
            continue
        Zc = Z if Z is not None else 6.0
        if abs((C.CX - (x + w / 2)) * Zc / C.F - np.polyval(center, Zc)) > 1.0:   # box centre must be in the ego lane
            continue
        patch = l[y: y + h, x: x + w]
        if np.abs(patch - patch[:, ::-1]).mean() / 255.0 > 0.15:
            continue
        dets.append(dict(box=(int(x), int(y), int(w), int(h)), Z_ground=None if clipped else Z, clipped=clipped,
                         mc_up=_upright_strict(fs, (x, y, w, h), RES_VEH) and Z is not None and
                         expected_parallax(fs.get("ds", 0.0), Z, h * Z / C.F) >= P_MIN))   # R6: decided upright (not undecided)
    return dets

LEG_MAX_M, LEG_DARK = 1.0, 70   # R8-23: max recovered leg length (m, adult leg ~0.8-0.95 m); dark-pixel level (max channel)

def _ped_legs(img, fs, roi, x, y, w, h, y_h, dark_ok=True):
    """R8-23: a torso-like blob (pedestrian size gate failed: h/w < 1.5 or height < 0.9 m) whose legs were lost by the
    foreground mask is extended downward over the central half of its columns, row by row, while the raw diff mask or a
    dark-pixel majority continues (one-row gaps allowed), inside the footprint ROI, up to LEG_MAX_M at the new foot range.
    Returns the (possibly extended) height."""
    yb = y + h
    Z = C.F * C.CAM_H / (yb - y_h)
    if h / w >= 1.5 and h * Z / C.F >= 0.9:
        return h
    c0, c1 = x + w // 4, max(x + (3 * w) // 4, x + w // 4 + 1)
    diff = fs.get("diff")
    dark = img[:, c0:c1].max(axis=2) < LEG_DARK
    end, gap, r = yb, 0, yb
    while r < C.IMG_H - 1:
        if not roi[r, (c0 + c1) // 2]:
            break
        ok = (diff is not None and diff[r, c0:c1].any()) or (dark_ok and dark[r].mean() > 0.5)   # R8-24 ped_legs_diff: diff only
        if ok:
            zr = C.F * C.CAM_H / max(r + 1 - y_h, 0.5)
            if (r + 1 - yb) * zr / C.F > LEG_MAX_M:
                break
            end, gap = r + 1, 0
        else:
            gap += 1
            if gap > 1:
                break
        r += 1
    return end - y if end - yb >= 2 else h

def detect_peds_occluders(img, center, y_h, fs):
    """R3 ROI: lane centre -5.8 m .. +5.5 m on the road-median mask (sidewalks excluded: they differ from the road).
    R4 (OPTS sidewalk_roi): footprint ROI -8.5 .. +8.4 m incl. both sidewalks on the lateral-profile foreground; the ROI
    is extended upward per column so bodies are not clipped, and a blob counts only if its foot is inside the footprint."""
    peds, occ = [], []
    if center is None or fs is None:
        return peds, occ
    if C.OPTS["sidewalk_roi"] and "fg" in fs:
        roi = lane_roi(center, y_h, img.shape, 8.4, 8.5, 45.0)
        up = np.maximum.accumulate(roi[::-1], 0)[::-1].copy()
        up[: int(y_h) + 3] = False
        mask = fs["fg"] & up
    else:
        roi = lane_roi(center, y_h, img.shape, 5.5, 5.8, 45.0)
        mask = roi & fs["diff"]
    stats, lab, ids = _blobs(mask, 8, open_=False, labels=True)
    cand = []
    for st, i in zip(stats, ids):
        x, y, w, h, area = st
        if not roi[min(y + h, C.IMG_H - 1) - 1: min(y + h + 2, C.IMG_H), x: x + w].any():
            continue                                    # foot not in the footprint ROI
        cand.append(tuple(st))
        if w > 20:                                      # large blob: try to split a pedestrian off its corridor side
            inner_left = (x + w / 2) > C.CX                # object right of centre -> corridor side is its left edge
            cand += _split_inner(lab, i, x, y, w, h, inner_left, max_cols=int(w * 0.4))
            if C.OPTS["ped_protrude"]:
                cand += [p + (True,) for p in _split_protrusions(lab, i, x, y, w, h)]
    for x, y, w, h, area, *prot in cand:
        yb = y + h
        r = yb - y_h
        fill = area / float(w * h)
        if r < 3 or fill < 0.4:
            continue
        if C.OPTS["ped_legs"] or C.OPTS["ped_legs_diff"]:
            h = _ped_legs(img, fs, roi, x, y, w, h, y_h, dark_ok=not C.OPTS["ped_legs_diff"])   # R8-23: dark legs missing from fg -> extend to the feet
            yb = y + h; r = yb - y_h
        clipped = yb >= C.IMG_H - 1
        Z = C.F * C.CAM_H / r
        hm, wm = h * Z / C.F, w * Z / C.F
        Yc = (C.CX - (x + w / 2)) * Z / C.F
        if not clipped and 0.9 <= hm <= 2.3 and 0.15 <= wm <= 1.0 and h / w >= 1.5:
            if prot and C.OPTS["protrude_strict"] and not _upright_strict(fs, (x, y, w, h), RES_PED):
                continue                                # R6: a protrusion must show mc residual itself (no "undecided")
            if _upright_ok(fs, (x, y, w, h), RES_PED, Z):
                peds.append(dict(box=(int(x), int(y), int(w), int(h)), Z=Z, Y=Yc))
        elif hm >= 1.3 and wm >= 1.0 and fill >= 0.28:   # van rear + diagonal side face, ROI-clipped: fill ~0.3
            if not _lit_ok(fs, x, y, w, h) or not _upright_ok(fs, (x, y, w, h), RES_OCC, None if clipped else Z):
                continue
            Y_in = (C.CX - (x if Yc < 0 else x + w)) * Z / C.F          # inner (corridor-side) edge
            straddle = (C.OPTS["cutin"] and not clipped and abs(Yc) <= C.CORRIDOR_HALF
                        and abs(Yc - float(np.polyval(center, Z))) > 1.0)    # R7-3: between ego-lane det (<= 1 m) and occluder
            if abs(Yc) > C.CORRIDOR_HALF or straddle:                 # beside the corridor, not the lead
                # R7-3: lateral position from the OUTER rear corner (blob's bottom 4 rows, side away from the bus): the
                # inner edge mixes in the side face (farther points), which drifts toward the lane as the bus approaches
                cols = np.flatnonzero(mask[max(yb - 4, 0): yb, x: x + w].any(0))
                xo = (x + (cols[-1] + 1 if Yc < 0 else cols[0])) if cols.size else (x + w if Yc < 0 else x)
                occ.append(dict(box=(int(x), int(y), int(w), int(h)), Z=None if clipped else Z, Y_in=Y_in,
                                Y_out=(C.CX - xo) * Z / C.F, inlane=straddle,
                                W_b=(cols.size if cols.size else w) * Z / C.F,        # R7-3b: bottom-rows metric width
                                res=residual_score(fs["res"], (x, y, w, h)) if fs.get("res") is not None else None,  # R8-2b
                                par=expected_parallax(fs["ds"], Z, h * Z / C.F) if fs.get("res") is not None else None))
    return peds, occ

_hog = None
def detect_peds_hog(img, upscale=2.0):
    """cv2.HOGDescriptor + default people detector (Dalal-Triggs) on the lower image, upscaled (64x128 window)."""
    global _hog
    if _hog is None:
        _hog = cv2.HOGDescriptor(); _hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    y0 = int(C.CY) - 60
    sub = cv2.resize(img[y0:], None, fx=upscale, fy=upscale)
    rects, _ = _hog.detectMultiScale(sub, winStride=(8, 8), padding=(8, 8), scale=1.05)
    return [(int(x / upscale), int(y / upscale) + y0, int(w / upscale), int(h / upscale)) for x, y, w, h in rects]
