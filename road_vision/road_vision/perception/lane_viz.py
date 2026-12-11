"""R10 diagnostics only (not used by the controller): draw what LaneDetector sees on one frame.
lane_overlay(img, lane, center) -> BGR panel: IPM ROI trapezoid (X 6-30 m, |Y| <= 6 m), fixed horizon CY and online
y_h, marking mask (white = top-hat white, yellow = HLS yellow, cyan = Sobel-x edge only), fitted left/right lines and
centre projected back to the image, estimated lateral offset text. est_lat(center) = -Y_centre(X = 0) (m, LEFT +):
the camera's offset from the fitted lane centre, positive when the camera is left of the centre."""
import numpy as np
import cv2
from .. import config as C
from . import distance as D
from .lane import marking_masks, binary_mask

def est_lat(center):
    return None if center is None else float(-np.polyval(center, 0.0))

def _poly_px(fit, x0=6.0, x1=30.0):
    X = np.linspace(x0, x1, 25)
    u, v = D.ground_to_pixel(X, np.polyval(fit, X))
    return np.int32(np.stack([u, v], 1))

def lane_overlay(img, lane, center, text=()):
    white, yellow, _, _, _ = marking_masks(img)
    edge_any = binary_mask(img) > 0
    o = img.copy()
    col = np.zeros_like(img)
    col[edge_any & ~white & ~yellow] = (255, 255, 0)
    col[white] = (255, 255, 255); col[yellow] = (0, 220, 255)
    m = edge_any | white | yellow
    o[m] = (0.4 * o[m] + 0.6 * col[m]).astype(np.uint8)
    roi = np.int32([D.ground_to_pixel(X, Y) for X, Y in ((30, 6), (30, -6), (6, -6), (6, 6))])
    cv2.polylines(o, [roi], True, (0, 255, 0), 1)
    cv2.line(o, (0, int(C.CY)), (C.IMG_W - 1, int(C.CY)), (128, 128, 128), 1)
    cv2.line(o, (0, int(round(lane.y_h))), (C.IMG_W - 1, int(round(lane.y_h))), (255, 0, 255), 1)
    for fit, c in ((lane.fits[0], (0, 0, 255)), (lane.fits[1], (255, 0, 0))):
        if fit is not None:
            cv2.polylines(o, [_poly_px(fit)], False, c, 2)
    if center is not None:
        cv2.polylines(o, [_poly_px(center)], False, (0, 255, 0), 2)
    lines = [f"conf {lane.conf:.2f}  est_lat {('%+.2f m' % est_lat(center)) if center is not None else 'None'}",
             f"mask px: white {int(white.sum())} yellow {int(yellow.sum())} edge {int(edge_any.sum())}"] + list(text)
    put_lines(o, lines)
    return o

def put_lines(o, lines, x=4, y=4):
    """Text block on a dark box (readable on any background)."""
    if not lines:
        return
    w = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] for s in lines) + 6
    sub = o[y:y + 16 * len(lines) + 4, x:x + w]
    sub[:] = (sub * 0.35).astype(np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(o, s, (x + 3, y + 14 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

def bev_panel(bev, lane, center, height=360):
    b = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR)
    for fit, c in ((lane.fits[0], (0, 0, 255)), (lane.fits[1], (255, 0, 0)), (center, (0, 255, 0))):
        if fit is not None:
            X = np.linspace(D.X_NEAR, D.X_FAR, 50)
            cc, rr = D.metres_to_bev(X, np.polyval(fit, X))
            cv2.polylines(b, [np.int32(np.stack([cc, rr], 1))], False, c, 2)
    return cv2.resize(b, (int(b.shape[1] * height / b.shape[0]), height), interpolation=cv2.INTER_NEAREST)
