"""Bus-stop marker: blue square sign above the horizon + white transverse stop line on the road.
Stop-line distance from its lowest image row: Z = f*H / (y_b - y_h)."""
import numpy as np
import cv2
from .. import config as C
from .distance import row_to_distance

def detect_sign(img):
    """Blue, roughly square blob above the horizon. Returns (bbox, Z_from_size) or None."""
    hsv = cv2.cvtColor(img[: int(C.CY)], cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (100, 150, 80), (130, 255, 255))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if w * h >= 12 and 0.5 < w / max(h, 1) < 2.0 and (best is None or w * h > best[2] * best[3]):
            best = (x, y, w, h)
    if best is None:
        return None
    return best, C.F * 1.0 / best[3]          # known 1.0 m sign height (pinhole size ratio)

T_MAX = 1.0          # m, max painted stop-line depth accepted (R7 thickness check)
W_RATIO_MAX = 1.6    # R7: white run width / lane width (a bus-stop line spans the ego lane, a lit gap between shadows the road)

def _row_width_m(white_row, uc, Z):
    """Width in metres of the contiguous white run through the lane centre column uc at range Z."""
    n = white_row.shape[0]
    c = int(min(max(uc, 0), n - 1))
    if not white_row[c]:
        idx = np.flatnonzero(white_row)
        if idx.size == 0:
            return 0.0
        c = int(idx[np.argmin(np.abs(idx - c))])
    l = c
    while l > 0 and white_row[l - 1]:
        l -= 1
    r = c
    while r < n - 1 and white_row[r + 1]:
        r += 1
    return (r - l + 1) * Z / C.F

def detect_stop_line(img, lane_center_px=None, y_h=C.CY):
    """Lowest image row of a white band spanning >=55 % of the ego-lane width. Returns (y_b, Z) or None.
    R7 (switches): contiguous row groups are checked for thickness (stop_thick) and width (stop_width); the lowest
    group that passes is the line."""
    hls = cv2.cvtColor(img[int(C.CY) + 4:], cv2.COLOR_BGR2HLS)
    l = hls[..., 1].astype(np.float32)
    white = ((l - cv2.blur(l, (1, 31))) > 30) & (hls[..., 2] < 70)      # vertical top-hat: bright transverse band
    rows = []
    for r in range(white.shape[0]):
        y = r + int(C.CY) + 4
        Z = row_to_distance(y, y_h)
        half_px = 0.5 * C.LANE_W * C.F / Z                  # half lane width in px at that range
        uc = C.CX if lane_center_px is None else lane_center_px(Z)
        u0, u1 = int(max(0, uc - 0.8 * half_px)), int(min(C.IMG_W, uc + 0.8 * half_px))
        if u1 - u0 > 4 and white[r, u0:u1].mean() > 0.55:
            rows.append((y, r, uc, Z))
    if not rows:
        return None
    if not (C.OPTS.get("stop_thick") or C.OPTS.get("stop_width")):
        y_b = rows[-1][0]
        return y_b, row_to_distance(y_b + 0.5, y_h)
    groups = []
    for it in rows:
        if groups and it[0] == groups[-1][-1][0] + 1:
            groups[-1].append(it)
        else:
            groups.append([it])
    for g in reversed(groups):                               # nearest (lowest) group first
        y_b = g[-1][0]
        Zb = row_to_distance(y_b + 0.5, y_h)
        if C.OPTS.get("stop_thick"):
            n_exp = int(np.ceil(C.F * C.CAM_H * T_MAX / (Zb * Zb))) + 1     # rows a T_MAX-deep band covers at Zb
            if len(g) > n_exp:
                continue
        if C.OPTS.get("stop_width"):
            _, r, uc, Z = g[-1]
            w = _row_width_m(white[r], uc, Z)
            depth = row_to_distance(g[0][0] - 0.5, y_h) - Zb
            if w > W_RATIO_MAX * C.LANE_W or (w > 0 and depth / w > 0.5 and len(g) > 1):
                continue
        return y_b, Zb
    return None
