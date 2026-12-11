"""Lateral background profile (R4 sec.3, sidewalk ROI). A straight-ish road scene is translation-invariant along the
road, so the background colour depends only on the lateral offset r from the lane centre (road, curb, sidewalk, verge).
Per band: median colour of the nearest 10 visible ground samples, blended into a slow EMA that is gated (|change|<30)
so passing objects, shadows and stains are not learned. A pixel is foreground if it differs from the band colour of
the ground point it would be (pixels of upright objects map farther along the same ray; they differ there as well)."""
import numpy as np
import cv2
from .. import config as C

R0, R1, DR = -20.0, 20.0, 0.25
NB = int((R1 - R0) / DR) + 1
XS = np.geomspace(6.0, 45.0, 30)
THR, GATE, ALPHA = 30.0, 30.0, 0.1

class BackgroundProfile:
    def __init__(self):
        self.P = None                                         # NB x 3 (BGR)

    def update(self, img, center, y_h):
        r = R0 + DR * np.arange(NB)
        X = XS[:, None]
        Y = np.polyval(center, X) + r[None, :]
        u = np.round(C.CX - C.F * Y / X).astype(int)
        v = np.round(y_h + C.F * C.CAM_H / X).astype(int) + np.zeros_like(u)
        ok = (u >= 0) & (u < C.IMG_W) & (v < C.IMG_H)
        samp = np.where(ok[..., None], img[np.clip(v, 0, C.IMG_H - 1), np.clip(u, 0, C.IMG_W - 1)].astype(np.float32), np.nan)
        rank = np.cumsum(ok, 0)
        samp[rank > 10] = np.nan                              # nearest 10 visible samples per band
        with np.errstate(all="ignore"):
            import warnings; warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(samp, 0)                       # NB x 3
        if self.P is None:
            self.P = med
        else:
            new = ~np.isnan(med[:, 0])
            init = np.isnan(self.P[:, 0]) & new
            self.P[init] = med[init]
            upd = new & ~init & (np.abs(med - self.P).max(1) < GATE)
            self.P[upd] += ALPHA * (med[upd] - self.P[upd])
        P = self.P.copy()                                     # fill unseen bands from the nearest seen band
        idx = np.where(~np.isnan(P[:, 0]))[0]
        if len(idx):
            near = idx[np.abs(np.arange(NB)[:, None] - idx[None, :]).argmin(1)]
            P = P[near]
        return P

    @staticmethod
    def band_image(center, y_h):
        """Per-pixel band index of the ground point each pixel would be (rows above y_h+2 -> -1)."""
        vv = np.arange(C.IMG_H)[:, None].astype(np.float32)
        uu = np.arange(C.IMG_W)[None, :].astype(np.float32)
        dv = vv - y_h
        Z = np.where(dv > 2, C.F * C.CAM_H / np.maximum(dv, 1e-3), np.nan)
        Y = (C.CX - uu) * Z / C.F
        rr = Y - np.polyval(center, np.nan_to_num(Z, nan=1.0))
        b = np.clip(np.round((rr - R0) / DR), 0, NB - 1)
        return np.where(np.isnan(Z), -1, b).astype(int)

K = 4   # bands (1 m): lateral tolerance for lane-centre fit error, so curb/verge boundaries are not foreground

def fg_mask(img, P, bands):
    """Foreground = outside the colour interval spanned by bands b-K..b+K (+-THR), any channel.
    R5: integer bounds (ceil/floor are exact for uint8 pixels) and one cv2.inRange with per-pixel bound images."""
    pad = np.pad(P, ((K, K), (0, 0)), mode="edge")
    win = np.stack([pad[i: i + NB] for i in range(2 * K + 1)])
    lo = np.clip(np.ceil(win.min(0) - THR), 0, 255).astype(np.uint8)
    hi = np.clip(np.floor(win.max(0) + THR), 0, 255).astype(np.uint8)
    y0 = int(np.argmax((bands >= 0).any(1)))               # rows above the horizon are never foreground
    b = np.maximum(bands[y0:], 0)
    d = np.zeros(bands.shape, bool)
    d[y0:] = (cv2.inRange(img[y0:], lo[b], hi[b]) == 0) & (bands[y0:] >= 0)
    return d
