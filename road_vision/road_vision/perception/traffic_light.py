"""R8-4b traffic light (HSV): a saturated, bright red / yellow / green lamp blob above the horizon inside a dark housing.
Range from the lamp row with a nominal lamp height (pinhole, like the stop line): Z = f (H_LAMP - CAM_H) / (y_h - y)."""
import numpy as np
import cv2
from .. import config as C

# m, nominal lamp-centre heights of a standard vertical 3-lamp overhead signal (red top). Fallback range only;
# real installations vary (4.5-6 m), the stop line gives the actual stop target.
H_LAMP = {"red": 5.5, "yellow": 5.08, "green": 4.66}
S_MIN, V_MIN = 100, 110   # loose: camera gain varies +-40 % and motion blur smears 2-px lamps into the housing
HUE = {"red": ((0, 10), (170, 180)), "yellow": ((15, 35),), "green": ((45, 90),)}
DARK_V = 90            # housing: >=2 pixels of the 2-px ring around the lamp darker than this

def detect_tl(img, y_h=C.CY):
    """Returns dict(color, box, Z) for the largest lamp blob above the horizon, or None."""
    top = int(y_h) - 2
    if top <= 4:
        return None
    hsv = cv2.cvtColor(img[:top], cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright = (s >= S_MIN) & (v >= V_MIN)
    best = None
    for col, rngs in HUE.items():
        m = np.zeros_like(bright)
        for a, b in rngs:
            m |= (h >= a) & (h <= b)
        m = (m & bright).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        for x, y, w, hh, area in st[1:]:
            if area < 2 or area > 400 or not (0.4 <= w / max(hh, 1) <= 2.5):
                continue
            x0, y0, x1, y1 = max(x - 2, 0), max(y - 2, 0), min(x + w + 2, img.shape[1]), min(y + hh + 2, top)
            ring = v[y0:y1, x0:x1].astype(np.float32).copy()
            ring[y - y0: y - y0 + hh, x - x0: x - x0 + w] = np.nan
            if np.sum(ring < DARK_V) < 2:          # NaN compares False: lamp pixels excluded
                continue
            if best is None or area > best[3]:
                best = (col, (int(x), int(y), int(w), int(hh)), y + hh / 2.0, int(area))
    if best is None:
        return None
    col, box, yc, _ = best
    Z = C.F * (H_LAMP[col] - C.CAM_H) / max(y_h - yc, 0.5)
    return dict(color=col, box=box, Z=Z)
