"""S5 (R6): right-rear mirror camera (same pinhole intrinsics, fixed mounting = calibration, not a map).
Non-road blobs (saturated or very dark pixels, opened) are back-projected from their foot pixel to the flat ground
and expressed in the bus frame (x forward from the front bumper, y left). Two zones:
  passengers: stop sidewalk / door area beside the bus, x in [-15, 1], y in [-10.5, -1.1] (foot back-projection is biased ~1.5 m outward at 8-12 m)
  vehicles:   adjacent right lane behind/beside the bus, x in [-45, 3], y in [-5.5, -1.1]."""
import math
import cv2
import numpy as np
from .. import config as C

YAW, RIGHT = -3 * math.pi / 4, 1.3
PAX_ZONE = (-15.0, 1.0, -10.5, -1.1)
VEH_ZONE = (-45.0, 3.0, -5.5, -1.1)

def _ground(u, v):
    if v <= C.CY + 2:
        return None
    X = C.CAM_H * C.F / (v - C.CY)
    Y = X * (C.CX - u) / C.F
    c, s = math.cos(YAW), math.sin(YAW)
    return X * c - Y * s, X * s + Y * c - RIGHT

def detect(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[..., 1] > 90) & (hsv[..., 2] > 40)) | (hsv[..., 2] < 32)
    g = img.astype(np.int16)
    grass = (g[..., 1] - g[..., 2] > 25) & (g[..., 1] - g[..., 0] > 15)
    sm = g.sum(axis=2) + 1
    road_brown = (np.abs(g[..., 0] / sm - 0.49) < 0.07) & (np.abs(g[..., 1] / sm - 0.31) < 0.05) & (np.abs(g[..., 2] / sm - 0.20) < 0.06)   # stop box paint, chromaticity (gain-invariant)
    m = (m & ~grass & ~road_brown).astype(np.uint8)
    m[: int(C.CY) - 60] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.dilate(m, np.ones((7, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    pax, veh = [], []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 60 or h < 10:
            continue
        p = _ground(x + w / 2, y + h)
        if p is None:
            continue
        bx, by = p
        if PAX_ZONE[0] <= bx <= PAX_ZONE[1] and PAX_ZONE[2] <= by <= PAX_ZONE[3]:
            pax.append((bx, by))
        if VEH_ZONE[0] <= bx <= VEH_ZONE[1] and VEH_ZONE[2] <= by <= VEH_ZONE[3]:
            veh.append((bx, by))
    return pax, veh
