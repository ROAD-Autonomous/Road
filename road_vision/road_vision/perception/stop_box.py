"""S6: bus-stop box occupancy from the camera only (IPM).
The box is a user-defined road marker of known size (blue paint, BOX_L = 12 m long, ends at the white stop line),
like the lane width a design rule, not map data.
occupancy = obstacle px / box px = 1 - (box-coloured px in the box region) / (box region px),
box region = [Zs, Zs + BOX_L] x (lane centre +- BOX_HALF), Zs = near edge of the paint found in the IPM.
Hue/saturation test (not brightness): a shadow keeps the hue, so it does not count as an obstacle."""
import numpy as np
import cv2
from .. import config as C
from .distance import M_IPM, BEV_W, BEV_H, X_FAR, MPP, metres_to_bev

BOX_L, BOX_HALF = 12.0, 1.2      # m (marker spec: 12 m x 2.9 m; sample the inner +-1.2 m)
OCC_THR = 0.5

def box_px(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return (hsv[..., 0] >= 100) & (hsv[..., 0] <= 130) & (hsv[..., 1] > 60) & (hsv[..., 2] > 25)

def box_occupancy(img, center):
    """Returns dict(Zs, occ, Zo, bev, rows) or None if the near edge of the box is not seen with the whole box in the IPM."""
    if center is None:
        return None
    bev = cv2.warpPerspective(img, M_IPM, (BEV_W, BEV_H), flags=cv2.INTER_NEAREST)
    m = box_px(bev)
    Xs = X_FAR - (np.arange(BEV_H) + 0.5) * MPP                  # row -> X (far at row 0)
    frac = np.zeros(BEV_H)
    for r in range(BEV_H):
        Yc = float(np.polyval(center, Xs[r]))
        c0, c1 = metres_to_bev(Xs[r], Yc + BOX_HALF)[0], metres_to_bev(Xs[r], Yc - BOX_HALF)[0]
        c0, c1 = int(max(0, c0)), int(min(BEV_W, c1))
        if c1 - c0 > 4:
            frac[r] = m[r, c0:c1].mean()
    # near edge: scanning from near (bottom row) to far, first 0.3 m run of rows that are > 60 % box paint
    good = frac > 0.6
    run, Zs = 0, None
    for r in range(BEV_H - 1, -1, -1):
        run = run + 1 if good[r] else 0
        if run >= 6:
            Zs = Xs[r + 5]
            break
    if Zs is None or Zs + BOX_L > X_FAR - 0.5:
        return dict(Zs=Zs, occ=None, Zo=None, bev=bev, frac=frac)
    sel = (Xs >= Zs) & (Xs <= Zs + BOX_L)
    occ = 1.0 - float(frac[sel].mean())
    # obstacle start: first 0.3 m run of rows inside the box with < 30 % paint
    Zo, run = None, 0
    for r in np.where(sel)[0][::-1]:
        run = run + 1 if frac[r] < 0.3 else 0
        if run >= 6:
            Zo = Xs[r + 5]
            break
    return dict(Zs=Zs, occ=occ, Zo=Zo, bev=bev, frac=frac)
