"""R8-30 parked-vs-moving monocular cues (measurement only; config OPTS["parked_cues"], default OFF, NOT wired into braking).
Both cues work on a car box (x0, y0, x1, y1) in two consecutive frames and the ego speed, so they run unchanged on CARLA
frames (det boxes or GT boxes). Ego motion is compensated with the flat-ground model of road_vision/config.py:
a static ground point at image row y moves dy = (y - y_h)^2 * v * dt / (F * CAM_H) px per frame (down the image).
  a) wheel_texture_change: tyre/wheel regions = bottom corners of the box (35 % of the width, lowest 25 % of the height).
     After aligning the previous patch by the box's own vertical shift (search +-2 px), the residual mean |diff| / patch std
     measures texture change inside the wheel (spokes / rim / tread rotating). A uniform painted wheel gives ~0.
  b) contact_band_motion: the dark under-car band's lower edge row vs a road-texture reference beside the car (same rows).
     Each shift minus its static-ground prediction leaves the car's own motion; the difference cancels the camera pitch
     rate (pitch shifts both rows by the same pixels). Returned as ground speed along the road, m/s (signed)."""
import math
import numpy as np
from road_vision import config as C

def static_shift(y, v, dt=C.DT, y_h=C.CY):
    """Expected per-frame row shift (px, + down) of a static ground point at row y for ego speed v."""
    return max(0.0, y - y_h) ** 2 * v * dt / (C.F * C.CAM_H)

def _gray(img):
    return img.mean(axis=2).astype(np.float32) if img.ndim == 3 else img.astype(np.float32)

def _shift_1d(a, b, max_s=6):
    """Sub-pixel shift s such that b(y) ~ a(y - s) (b moved down by s); None if no texture."""
    a = a - a.mean(); b = b - b.mean()
    if a.std() < 1.5 or b.std() < 1.5 or len(a) < 2 * max_s + 4:
        return None
    sc = []
    for s in range(-max_s, max_s + 1):
        if s >= 0:
            x, y = a[:len(a) - s], b[s:]
        else:
            x, y = a[-s:], b[:len(b) + s]
        sc.append(float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-6)))
    k = int(np.argmax(sc))
    if 0 < k < len(sc) - 1:                                       # parabola refinement
        d = sc[k - 1] - 2 * sc[k] + sc[k + 1]
        off = 0.5 * (sc[k - 1] - sc[k + 1]) / d if d != 0 else 0.0
    else:
        off = 0.0
    return k - max_s + off

def band_edge_row(g, box):
    """Row of the strongest dark->bright transition (under-car band -> road) near the box bottom, sub-pixel."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    h = max(4, y1 - y0)
    r0, r1 = max(1, y1 - h // 3), min(g.shape[0] - 2, y1 + max(4, h // 4))
    c0, c1 = max(0, x0), min(g.shape[1], x1)
    if r1 - r0 < 3 or c1 - c0 < 3:
        return None
    prof = g[r0:r1, c0:c1].mean(axis=1)
    grad = np.diff(prof)
    k = int(np.argmax(grad))
    if grad[k] < 6.0:
        return None
    if 0 < k < len(grad) - 1:
        d = grad[k - 1] - 2 * grad[k] + grad[k + 1]
        k = k + (0.5 * (grad[k - 1] - grad[k + 1]) / d if d != 0 else 0.0)
    return r0 + k + 0.5

def contact_band_motion(prev, cur, box_prev, box_cur, v, dt=C.DT, ref_w=40):
    """Cue b: car ground speed (m/s, + = away from the camera) from the band edge vs road texture beside the car.
    Returns (v_rel, detail) or (None, reason)."""
    gp, gc = _gray(prev), _gray(cur)
    yb_p, yb_c = band_edge_row(gp, box_prev), band_edge_row(gc, box_cur)
    if yb_p is None or yb_c is None or yb_c <= C.CY + 2:
        return None, "no band edge"
    x0, _, x1, _ = box_cur
    if (x0 + x1) / 2 < C.CX:                                      # reference strip on the side facing the image centre
        c0, c1 = int(x1) + 2, int(x1) + 2 + ref_w
    else:
        c0, c1 = int(x0) - 2 - ref_w, int(x0) - 2
    c0, c1 = max(0, c0), min(gc.shape[1], c1)
    r0, r1 = int(yb_c) - 12, min(gc.shape[0], int(yb_c) + 24)
    if c1 - c0 < 8 or r0 <= C.CY:
        return None, "no reference strip"
    d_ref = _shift_1d(gp[r0:r1, c0:c1].mean(axis=1), gc[r0:r1, c0:c1].mean(axis=1))
    if d_ref is None:
        return None, "no road texture"
    y_ref = (r0 + r1) / 2
    pitch_rate = d_ref - static_shift(y_ref, v, dt)               # common camera motion (pitch) in px/frame
    own = (yb_c - yb_p) - static_shift(yb_c, v, dt) - pitch_rate  # band shift not explained by ego motion or pitch
    Z = C.F * C.CAM_H / (yb_c - C.CY)
    v_rel = -own / dt * Z * Z / (C.F * C.CAM_H)                    # row moving up (own < 0) = moving away (+)
    own0 = (yb_c - yb_p) - static_shift(yb_c, v, dt)              # variant without the road reference (pitch not cancelled)
    v_noref = -own0 / dt * Z * Z / (C.F * C.CAM_H)
    return float(v_rel), dict(yb=yb_c, Z=Z, d_ref=d_ref, own_px=own, v_noref=float(v_noref))

def wheel_texture_change(prev, cur, box_prev, box_cur):
    """Cue a: normalised residual texture change in the two wheel regions after vertical alignment; None if too small."""
    gp, gc = _gray(prev), _gray(cur)
    out = []
    for side in (0, 1):
        vals = []
        for g, box in ((gp, box_prev), (gc, box_cur)):
            x0, y0, x1, y1 = box
            w, h = x1 - x0, y1 - y0
            wx0 = x0 if side == 0 else x1 - 0.35 * w
            vals.append((int(round(wx0)), int(round(y1 - 0.25 * h)), int(round(wx0 + 0.35 * w)), int(round(y1))))
        (a0, b0, a1, b1), (c0, d0, c1, d1) = vals
        pw, ph = min(a1 - a0, c1 - c0), min(b1 - b0, d1 - d0)
        if pw < 3 or ph < 3:
            continue
        pc = gc[d1 - ph:d1, c0:c0 + pw]
        best = None
        for s in (-2, -1, 0, 1, 2):
            r = b1 - ph + s
            if r < 0 or r + ph > gp.shape[0] or a0 < 0 or a0 + pw > gp.shape[1]:
                continue
            pp = gp[r:r + ph, a0:a0 + pw]
            if pp.shape != pc.shape:
                continue
            e = float(np.abs(pc - pp).mean())
            best = e if best is None else min(best, e)
        if best is not None:
            out.append(best / (pc.std() + 5.0))
    return float(np.mean(out)) if out else None
