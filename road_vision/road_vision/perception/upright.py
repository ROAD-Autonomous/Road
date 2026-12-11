"""Ground-plane verification of obstacle candidates.
1) Motion-compensated IPM differencing: anything painted on the road (shadow, stain, marking) lies on the ground plane,
   so the previous IPM shifted/rotated by ego odometry overlaps the current IPM exactly. Upright or moving objects
   do not (they smear radially in IPM) -> residual. Relative pitch between the two frames is found by a small search
   over pitch-specific IPM homographies (min SAD).  [Bertozzi & Broggi GOLD-style IPM obstacle detection, monocular+motion]
   (R5: the R4 chroma shadow mask and apparent-height check were removed; mc alone gave the same or better results.)"""
import math
from collections import deque
import numpy as np
import cv2
from .. import config as C
from .distance import ground_to_pixel_pitched

X0, X1, YH, RES = 5.5, 45.0, 7.0, 0.1
IW, IH = int(2 * YH / RES), int((X1 - X0) / RES)
PITCHES = np.radians(np.arange(-0.3, 0.301, 0.1))
# R7-5: the camera pitch change across the ~2.5 m baseline reaches 1.0 deg with noise ON (+-0.5 deg at 0.7 Hz) and the
# +-0.3 deg search saturated in 73-77 % of frames -> horizontal ground edges (shadow bands, curbs) left residual = "upright"
PITCHES_W = np.radians(np.round(np.arange(-1.2, 1.201, 0.1), 2))
RES_THR = 25          # residual threshold on blurred L (pixel noise sigma 8 -> ~4 after blur)

def _H(th):
    src = np.float32([ground_to_pixel_pitched(X, Y, th) for X, Y in [(X1, YH), (X1, -YH), (X0, -YH), (X0, YH)]])
    dst = np.float32([[0, 0], [IW, 0], [IW, IH], [0, IH]])
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src)

def _to_m(col, row):
    return X1 - row * RES, YH - col * RES

def _to_px(X, Y):
    return (YH - Y) / RES, (X1 - X) / RES

class GroundMotion:
    """Ground-plane homography between a reference frame and now, from odometry + searched relative pitch.
    The previous image is warped through it; ground texture (shadow, stain, paint) cancels, upright/moving edges do not.
    Static-object parallax ~ f*ds*h*(H-h)/(H*X^2) px, so the baseline is large (~2.5 m)."""
    DS_MIN, DS_T, DS_MAX = 0.8, 2.5, 3.5

    def __init__(self):
        self.wide = C.OPTS["mc_pitch_wide"]
        self.P = PITCHES_W if self.wide else PITCHES
        self.Hs = [_H(th) for th in self.P]
        self.i0 = int(np.argmin(np.abs(self.P)))
        self.buf = deque(maxlen=60)                       # (L image, odometry s, yaw)
        self.s = self.psi = self.ds = 0.0
        self.last = None
        self.k, self.tau, self.rel = 0, None, None        # R8-17: frame count; lag (s) and relative pitch (rad) of the last match

    def update(self, img, v, steer, dt):
        """Returns (residual mask in image coords or None, relative pitch rad)."""
        self.s += v * dt
        self.psi += v * math.tan(steer) / C.WHEELBASE * dt
        L = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        cands = [e for e in self.buf if self.DS_MIN <= self.s - e[1] <= self.DS_MAX]
        self.k += 1
        self.buf.append((L, self.s, self.psi, self.k))
        if not cands:
            self.last = None
            self.tau = self.rel = None
            return None, 0.0
        ref = min(cands, key=lambda e: abs(self.s - e[1] - self.DS_T))
        ds, dpsi = self.s - ref[1], self.psi - ref[2]
        self.ds = ds
        dx, dy = ds, ds * dpsi / 2 + C.CAM_FWD * dpsi
        c, s_ = math.cos(dpsi), math.sin(dpsi)
        pts = [(0.0, 0.0), (IW, 0.0), (0.0, IH)]
        dst = []
        for col, row in pts:
            X, Y = _to_m(col, row)
            dst.append(_to_px((X - dx) * c + (Y - dy) * s_, -(X - dx) * s_ + (Y - dy) * c))
        A = np.vstack([cv2.getAffineTransform(np.float32(pts), np.float32(dst)), [0, 0, 1]])
        G = A @ self.Hs[self.i0][0]                        # ref image -> current IPM (ref pitch taken as 0)
        near = slice(int(IH * 0.6), IH)
        best, bi = None, self.i0
        pred_ipm = cv2.warpPerspective(ref[0], G, (IW, IH), borderValue=-1)
        def sad_at(i):
            w = cv2.warpPerspective(L, self.Hs[i][0], (IW, IH), borderValue=-1)
            ok = (w[near] >= 0) & (pred_ipm[near] >= 0)
            return np.abs(w[near] - pred_ipm[near])[ok].mean() if ok.sum() >= 500 else None
        # relative pitch: min SAD on near road rows (wide: 0.2 deg coarse grid, then the two 0.1 deg neighbours)
        idx = range(self.i0 % 2, len(self.P), 2) if self.wide else range(len(self.P))
        for i in idx:
            sad = sad_at(i)
            if sad is not None and (best is None or sad < best):
                best, bi = sad, i
        if self.wide and best is not None:
            for i in (bi - 1, bi + 1):
                if 0 <= i < len(self.P):
                    sad = sad_at(i)
                    if sad is not None and sad < best:
                        best, bi = sad, i
        self.tau, self.rel = (self.k - ref[3]) * dt, (float(self.P[bi]) if best is not None else None)
        Himg = self.Hs[bi][1] @ G                          # ref image -> current image via ground plane
        pred = cv2.warpPerspective(ref[0], Himg, (C.IMG_W, C.IMG_H), borderValue=-1)
        res = (np.abs(L - pred) > RES_THR) & (pred >= 0)
        self.last = (res, L, pred)
        return res, float(self.P[bi])

def expected_parallax(ds, Z, h_m):
    """Static upright object of height h_m at range Z, baseline ds: max image displacement relative to the ground-plane
    prediction, f*ds*h(H-h)/(H Z^2) px, maximal at h = H/2. Moving objects add their own motion on top."""
    h = min(h_m, C.CAM_H / 2)
    return C.F * ds * h * (C.CAM_H - h) / (C.CAM_H * Z * Z)

P_MIN = 2.5   # px: below this a static upright object cannot be told from a flat patch -> verification undecided

def residual_score(res_img, box):
    """Residual pixels in the 3-px-dilated box divided by its perimeter (= mean parallax/motion band width in px)."""
    if res_img is None:
        return None
    x, y, w, h = box
    x0, y0 = max(0, x - 3), max(0, y - 3)
    return float(res_img[y0: y + h + 3, x0: x + w + 3].sum()) / (2.0 * (w + h + 6))

def residual_frac(res_img, mask_or_box):
    """Fraction of residual pixels inside a blob's (3 px dilated) bounding box, relative to the box area."""
    if res_img is None:
        return None
    x, y, w, h = mask_or_box
    x0, y0 = max(0, x - 3), max(0, y - 3)
    return float(res_img[y0: y + h + 3, x0: x + w + 3].mean())

def contact_motion(res_img, box, rows=(3, 2)):
    """R7-3c: ground-contact test. The bottom edge of an obstacle (tyres, underbody shadow) lies on the ground plane, so for
    a parked object it is predicted exactly by the motion-compensated ground homography (static parallax at h~0.1 m is
    < 0.1 px); a moving object's contact edge moved by its own motion during the baseline -> residual band along it.
    Returns the fraction of box columns with residual in rows [yb - rows[0], yb + rows[1]), or None without a baseline."""
    if res_img is None:
        return None
    x, y, w, h = box
    yb = y + h
    band = res_img[max(0, yb - rows[0]): min(C.IMG_H, yb + rows[1]), max(0, x): min(C.IMG_W, x + w)]
    if band.size == 0:
        return None
    return float(band.any(0).mean())


VS_T = 20.0   # R8-6a: |d/dx| of the (1x3 vertically blurred) max-channel image counted as a vertical-edge pixel

def vertical_structure(img, box):
    """R8-6a: an upright vehicle rear has two side edges spanning its height; a flat road patch (shadow band) has
    only horizontal edges. Score = min over the left/right box halves of the best column's fraction of rows with a
    same-sign horizontal gradient > VS_T. Calibrated (noise ON, running median of 10): shadow bands 0.0-0.29,
    vehicle rears 0.19-0.92."""
    x, y, w, h = (int(v) for v in box)
    x0, y0 = max(x, 0), max(y, 0)
    b = img[y0: y + h, x0: x + w]
    if b.shape[0] < 5 or b.shape[1] < 5:
        return None
    g = cv2.blur(b.max(axis=2).astype(np.float32), (1, 3))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[1:-1] / 4.0
    sc = np.maximum((gx > VS_T).mean(axis=0), (gx < -VS_T).mean(axis=0))
    m = sc.shape[0] // 2
    return float(min(sc[:m].max(), sc[m:].max()))
