"""Flat-ground monocular geometry: pixel <-> metre, IPM homography."""
import numpy as np
import cv2
from .. import config as C

def ground_to_pixel(X, Y):
    """Ground point (X fwd, Y left, metres, camera frame) -> image (u, v)."""
    return C.CX - C.F * Y / X, C.CY + C.F * C.CAM_H / X

def row_to_distance(y_b, y_h=C.CY):
    """Z = f*H / (y_b - y_h). y_h: fixed (CY) or online horizon estimate."""
    dy = y_b - y_h
    return C.F * C.CAM_H / dy if dy > 0.5 else float("inf")

# IPM: ground rectangle X in [6, 30] m, Y in [-6, 6] m -> bird image 240 x 480 at 0.05 m/px
X_NEAR, X_FAR, Y_HALF, MPP = 6.0, 30.0, 6.0, 0.05
BEV_W, BEV_H = int(2 * Y_HALF / MPP), int((X_FAR - X_NEAR) / MPP)
_src = np.float32([ground_to_pixel(X, Y) for X, Y in [(X_FAR, Y_HALF), (X_FAR, -Y_HALF), (X_NEAR, -Y_HALF), (X_NEAR, Y_HALF)]])
_dst = np.float32([[0, 0], [BEV_W, 0], [BEV_W, BEV_H], [0, BEV_H]])
M_IPM = cv2.getPerspectiveTransform(_src, _dst)
M_INV = cv2.getPerspectiveTransform(_dst, _src)

def bev_to_metres(col, row):
    return X_FAR - row * MPP, Y_HALF - col * MPP

def metres_to_bev(X, Y):
    return (Y_HALF - Y) / MPP, (X_FAR - X) / MPP

def ground_to_pixel_pitched(X, Y, th):
    """Ground point -> image with camera pitch th (rad, + = nose down)."""
    Zr = -C.CAM_H
    Xc = X * np.cos(th) - Zr * np.sin(th)
    Uc = X * np.sin(th) + Zr * np.cos(th)
    return C.CX - C.F * Y / Xc, C.CY - C.F * Uc / Xc
