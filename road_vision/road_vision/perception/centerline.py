"""R15 yellow centre line (right-hand traffic invariant, CARLA R15 route_ppt).

After the R15 left turn the bus entered the oncoming lane: the yellow double centre line was on its RIGHT (overlay_040)
and the lane fit followed the left road edge. In right-hand traffic the yellow centre line of a two-way road is always
on the LEFT of a correctly placed bus. yellow_line() finds a long, straight, narrow yellow ground line in the IPM view:
yellow pixels (lane.marking_masks HLS yellow) warped to the 0.05 m/px BEV, rows X in [X_NEAR, X_MAX]; for a small set
of slopes the pixels are binned by their offset at X 8 m (BIN_M bins); the best bin must hold >= MIN_PX pixels spread
over >= MIN_ROWS of the BEV rows (a line, not a flower bed or a sign), and those pixels give a least-squares
Y = a + b X. Returns dict(y8, slope, n, rows) (camera frame, Y left +) or None."""
import numpy as np
import cv2
from . import distance as D
from .lane import marking_masks

X_MAX, BIN_M, MIN_PX, MIN_ROWS = 20.0, 0.3, 150, 0.35
SLOPES = np.linspace(-0.35, 0.35, 15)


def yellow_line_from_mask(mask):
    """Fit the yellow centre line Y = a + b*(X - 8) in IPM from an arbitrary image-space boolean/uint8 mask
    (either learned aux_seg yellow_center mask or legacy HLS yellow mask). Returns dict(y8, slope, n, rows, total) or None."""
    if mask is None:
        return None
    yel = np.asarray(mask, dtype=np.uint8)
    if yel.ndim != 2 or yel.size == 0:
        return None
    b = cv2.warpPerspective(yel, D.M_IPM, (D.BEV_W, D.BEV_H), flags=cv2.INTER_NEAREST)
    r0 = int((D.X_FAR - X_MAX) / D.MPP)
    rows, cols = np.nonzero(b[r0:])
    total = len(rows)
    if total < MIN_PX:
        return None
    X, Y = D.bev_to_metres(cols, rows + r0)
    dx = X - 8.0
    n_rows = D.BEV_H - r0
    # Fast histogram peak search using bincount instead of repeated np.unique sorting
    step = 2 if total > 1500 else 1
    Ys, dxs = Y[::step], dx[::step]
    inv_bin = 1.0 / BIN_M
    best = None
    for s in SLOPES:
        k = np.floor((Ys - s * dxs) * inv_bin).astype(np.int32)
        k0 = int(k.min())
        cnts = np.bincount(k - k0)
        i = int(np.argmax(cnts))
        c = int(cnts[i])
        if best is None or c > best[0]:
            best = (c, s, k0 + i)
    _, s, k = best
    off = Y - s * dx
    m = np.abs(off - (k + 0.5) * BIN_M) <= BIN_M          # the bin and half a bin each side (a double line ~0.3 m)
    cnt = int(m.sum())
    if cnt < MIN_PX:
        return None
    nr = int(np.bincount(rows[m]).astype(bool).sum())
    if nr < MIN_ROWS * n_rows:
        return None
    xm, ym = dx[m], Y[m]
    x_bar, y_bar = float(xm.mean()), float(ym.mean())
    dxm = xm - x_bar
    denom = float((dxm * dxm).sum())
    sl = float((dxm * (ym - y_bar)).sum() / denom) if denom > 1e-9 else 0.0
    a = y_bar - sl * x_bar
    return dict(y8=float(a), slope=float(sl), n=cnt, rows=nr, total=total)


def yellow_line(img, mask=None):
    """Find the yellow centre line from an optional precomputed mask, or fallback to HLS marking_masks(img)[1]."""
    yel = marking_masks(img)[1] if mask is None else mask
    return yellow_line_from_mask(yel)
