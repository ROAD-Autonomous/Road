"""Local top-hat white + HLS yellow + Sobel-x -> IPM -> histogram sliding window -> 2nd-order fit Y = aX^2 + bX + c (metres).
Also estimates the horizon row y_h online from the lane vanishing point (pitch compensation)."""
import math
import numpy as np
import cv2
from .. import config as C
from . import distance as D
from . import crosswalk

_mm = [None, None]

def marking_masks(img):
    """(white, yellow, L, top-hat, HLS). Cached for the last image object: lane and free-space stages share it (R5)."""
    if _mm[0] is img:
        return _mm[1]
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    h, l, s = hls[..., 0], hls[..., 1].astype(np.float32), hls[..., 2]
    tophat = l - cv2.blur(l, (41, 1))                  # bright vs local background: robust to gain/shadow
    white = (tophat > 30) & (s < 70)
    yellow = (h > 15) & (h < 35) & (s > 100) & (l > 40)
    _mm[:] = img, (white, yellow, l, tophat, hls)
    return _mm[1]

def binary_mask(img):
    white, yellow, l, tophat, _ = marking_masks(img)
    sx = np.abs(cv2.Sobel(l, cv2.CV_32F, 1, 0, ksize=3))
    edge = (sx > 60) & (tophat > 20)
    return ((white | yellow | edge) * 255).astype(np.uint8)

RIDGE_K, RIDGE_DL = 7, 12.0   # R14 lane_ridge: BEV px (0.35 m) to each side, min L difference to BOTH sides
BAND_NEAR = (0.3, 3.9)        # R14 lane_band: |Y| of a line at X 8 m (camera frame), m; lane 3.5 m, bus offset <= ~1 m
BAND_SLOPE, BAND_CURV = 0.3, 0.06   # max |dY/dX| at 8 m, max |2a| (1/m; R 17 m) of a lane-line fit outside junctions

def ridge_bev(img):
    """R14: a painted line is a narrow bright RIDGE (darker road on both sides 0.35 m away); a curb / sidewalk border /
    kerb shadow is a STEP (bright on one side only). Lightness warped to the 0.05 m/px BEV, so the test width is metric."""
    l = marking_masks(img)[2]
    lb = cv2.warpPerspective(l, D.M_IPM, (D.BEV_W, D.BEV_H), flags=cv2.INTER_LINEAR)
    k = RIDGE_K
    left = np.empty_like(lb); right = np.empty_like(lb)
    left[:, k:] = lb[:, :-k]; left[:, :k] = lb[:, :1]
    right[:, :-k] = lb[:, k:]; right[:, -k:] = lb[:, -1:]
    r = ((lb - left) > RIDGE_DL) & ((lb - right) > RIDGE_DL)
    return cv2.dilate(r.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

OUT_M = 0.3                 # R20 lane_asphalt: a line > OUT_M m on the sidewalk side of the asphalt edge is rejected
CURB_Y = (1.0, 4.0)         # R22: curb evidence = every right asphalt edge 1-4 m right (R22b ppt t12-13 junction mouth:
                            #   edges at the 6 m BEV border, -4.9 to -6.0 -> gate off; R20 t73.25-74.00: -1.8 to -3.7)
CURB_M = 0.8                # a right line within CURB_M of the right asphalt edge is the curb / road edge, not the lane line


def asphalt_bev(img):
    """R20: seed a bottom-centre patch (bus front, near asphalt). Pixels with HLS L/S close to the seed median
    (measured asphalt L 104-151 / S 14-18 vs sidewalk L 155-211 / S 18-48 on r20 raw_073.50-075.00) and the
    seed-connected component, warped to BEV and eroded 1 px to break thin leaks."""
    white, yellow, L, _, hls = marking_masks(img)
    S = hls[:, :, 2].astype(np.float32)
    H, W = L.shape
    seed = (slice(int(0.86 * H), int(0.97 * H)), slice(int(0.40 * W), int(0.60 * W)))
    pL, pS = L[seed], S[seed]
    ok = (pL > 90) & (pL < 155) & (pS < 25)
    if int(ok.sum()) < 50:
        return None
    Lm, Sm = float(np.median(pL[ok])), float(np.median(pS[ok]))
    road = (np.abs(L - Lm) <= 30) & (S <= max(Sm + 8, 22))
    road = road | white | yellow
    lab = cv2.connectedComponents(road.astype(np.uint8), 8)[1]
    sl = set(int(x) for x in np.unique(lab[seed])) - {0}
    if not sl:
        return None
    mask = (lab == max(sl, key=lambda k: int((lab[seed] == k).sum()))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    bev = cv2.warpPerspective(mask, D.M_IPM, (D.BEV_W, D.BEV_H), flags=cv2.INTER_NEAREST)
    return cv2.erode(bev, np.ones((3, 3), np.uint8))


def road_edges(bev, X):
    """Asphalt left/right Y (left +) at ground X, walking out from Y=0 to the first gap. None if that row is empty."""
    if bev is None:
        return None
    r = int(np.clip(round((D.X_FAR - X) / D.MPP), 0, D.BEV_H - 1))
    row = bev[r] > 0
    mid = int(round(D.Y_HALF / D.MPP))
    if not row[mid]:
        xs = np.where(row)[0]
        if len(xs) == 0:
            return None
        mid = int(xs[np.argmin(np.abs(xs - mid))])
    lo = hi = mid
    while lo > 0 and row[lo - 1]:
        lo -= 1
    while hi < len(row) - 1 and row[hi + 1]:
        hi += 1
    return D.Y_HALF - lo * D.MPP, D.Y_HALF - hi * D.MPP


class LatOdoGate:
    """R20/R21 lat_odo_gate: when a real measurement exists, reject an est_lat jump the bicycle model cannot produce.
    The gate never fabricates a measurement: no input (conf 0 / no centre) is passed through untouched (CARLA R21:
    emitting a predicted centre at conf 0.5 erased every conf 0 frame, 137->0 / 114->0, and blocked turn-exit
    relock). A rejected jump also returns conf 0. Internal prediction is only a reference for the jump test.
    Hold budget: MAX_M or MAX_S, whichever first; RELOCK_N consistent new measurements (or expiry) accept the new fit."""
    SLACK, MAX_M, MAX_S, RELOCK_N = 0.15, 15.0, 0.5, 5   # m/frame at 20 Hz; m; s; frames

    def __init__(self):
        self.reset()

    def reset(self):
        self.center, self.cand, self.held, self.held_t, self.n_ok = None, None, 0.0, 0.0, 0

    def _predict(self, v, steer, dt):
        if self.center is None:
            return None
        w = v * math.tan(steer) / C.WHEELBASE
        psi, xc, yc = w * dt, v * dt, w * C.CAM_FWD * dt
        c, s = math.cos(psi), math.sin(psi)
        X = np.linspace(6.0, 20.0, 15)
        Y = np.polyval(self.center, X)
        Xp, Yp = (X - xc) * c + (Y - yc) * s, -(X - xc) * s + (Y - yc) * c
        m = (Xp > 4.0) & (Xp < 25.0)
        return np.polyfit(Xp[m], Yp[m], 2) if int(m.sum()) >= 6 else self.center

    def step(self, center, conf, v, steer, dt):
        """Returns the measurement, or (None, 0) if it is a rejected jump or was already missing. Never a predicted centre."""
        if conf <= 0:
            center = None                                 # detect keeps the last centre at conf 0: that is not a new measurement
        pred = self._predict(v, steer, dt)
        if pred is not None:
            self.center = pred                            # advance the reference only
        if center is None:
            if pred is not None:
                self.held += v * dt
                self.held_t += dt
                if self.held >= self.MAX_M or self.held_t >= self.MAX_S - 1e-9:
                    self.reset()
            return None, 0.0                              # pass through: do not invent a measurement
        lim = self.SLACK * max(dt / C.DT, 1.0)
        jumped = pred is not None and abs(float(np.polyval(center - pred, 0.0))) > lim
        if not jumped:
            self.center, self.cand, self.held, self.held_t, self.n_ok = center, None, 0.0, 0.0, 0
            return center, conf
        if self.cand is not None and abs(float(np.polyval(center - self.cand, 0.0))) <= lim:
            self.n_ok += 1
        else:
            self.n_ok = 1
        self.cand = center
        self.held += v * dt
        self.held_t += dt
        if self.n_ok >= self.RELOCK_N or self.held >= self.MAX_M or self.held_t >= self.MAX_S - 1e-9:
            self.center, self.cand, self.held, self.held_t, self.n_ok = center, None, 0.0, 0.0, 0
            return center, conf                           # relock / window expired: accept the new measurement
        return None, 0.0                                  # reject the jump; no fabricated centre


def band_ok(fit, side):
    """R14: a line fit is a lane line of the ego lane only if it lies in its side band near the bus, runs roughly along
    the bus axis and is not curled (a curb arc at a junction corner fits a steep / strongly curved parabola)."""
    y8 = float(np.polyval(fit, 8.0)); sl = float(np.polyval(np.polyder(fit), 8.0))
    lo, hi = BAND_NEAR
    inside = lo <= y8 <= hi if side == 0 else -hi <= y8 <= -lo
    return inside and abs(sl) <= BAND_SLOPE and abs(2 * fit[0]) <= BAND_CURV

class LaneDetector:
    N_WIN, MARGIN_PX, MINPIX, CONF_PIX = 10, 14, 15, 300
    HOLD_DECAY, MAX_DC = 0.85, 0.1      # R5: held-fit confidence decay per frame; max centre change m/frame

    def __init__(self):
        self.fits = [None, None]
        self.hold_conf = [0.0, 0.0]
        self.center = None
        self.conf = 0.0
        self.y_h = C.CY                 # online horizon estimate (EMA 0.5)
        self.vp_raw = None              # per-frame raw vanishing row (None if invalid), for offline filter tests
        self.cw_X = None

    def _sliding(self, bev, base_col):
        ys, xs = bev.nonzero()
        hw = D.BEV_H // self.N_WIN
        col, keep = base_col, []
        for w in range(self.N_WIN):
            r1, r0 = D.BEV_H - w * hw, D.BEV_H - (w + 1) * hw
            idx = ((ys >= r0) & (ys < r1) & (np.abs(xs - col) < self.MARGIN_PX)).nonzero()[0]
            keep.append(idx)
            if len(idx) > self.MINPIX:
                col = xs[idx].mean()
        idx = np.concatenate(keep)
        return xs[idx], ys[idx]

    def _prior(self, bev, fit):
        ys, xs = bev.nonzero()
        X, Y = D.bev_to_metres(xs, ys)
        m = np.abs(Y - np.polyval(fit, X)) < 0.5
        return xs[m], ys[m]

    def _image_line(self, xs, ys, mask):
        """Lane pixels (BEV) -> image coords via inverse IPM -> coarse line u = m*v + b (X <= 20 m),
        then keep raw image mask pixels within +-4 px of it (removes BEV quantisation). Returns (v, u) arrays."""
        X, _ = D.bev_to_metres(xs, ys)
        sel = X <= 25.0
        if sel.sum() < 30:
            return None
        pts = cv2.perspectiveTransform(np.float32(np.stack([xs[sel], ys[sel]], 1))[None], D.M_INV)[0]
        v0, v1 = int(pts[:, 1].min()), int(min(pts[:, 1].max(), C.IMG_H - 1))
        if v1 - v0 < 15:
            return None
        m, b = np.polyfit(pts[:, 1], pts[:, 0], 1)
        vv, uu = mask[v0:v1 + 1].nonzero()
        vv = vv + v0
        keep = np.abs(uu - (m * vv + b)) < 4
        if keep.sum() < 30:
            return None
        return vv[keep].astype(np.float64), uu[keep].astype(np.float64)

    @staticmethod
    def _vanishing_row(left, right):
        """Flat-ground curved-lane model: a lane line Y = c0 + c1 X + c2 X^2 images to
        u = A + B*w + C/w with w = v - y_h, A = cx - f*c1 and C = -f^2*H*c2 shared by both lines, B = -c0/H per line.
        Grid-search y_h, linear least squares for (A, C, B_l, B_r); pick min residual."""
        v = np.concatenate([left[0], right[0]]); u = np.concatenate([left[1], right[1]])
        isl = np.r_[np.ones(len(left[0])), np.zeros(len(right[0]))]
        def fit(yh):
            w = v - yh
            if w.min() <= 2:
                return np.inf
            M = np.stack([np.ones_like(w), 1 / w, w * isl, w * (1 - isl)], 1)
            res = np.linalg.lstsq(M, u, rcond=None)[1]
            return res[0] if len(res) else np.inf
        grid = np.arange(C.CY - 20, C.CY + 20.01, 1.0)
        best = grid[int(np.argmin([fit(g) for g in grid]))]
        fine = np.arange(best - 1, best + 1.001, 0.1)
        return fine[int(np.argmin([fit(g) for g in fine]))]

    def _apply_asphalt(self, img, fits, confs):
        """Reject lines on the sidewalk side of the asphalt edge; a right line on the curb is not a lane line."""
        self.y_r = None
        bev = asphalt_bev(img)
        if bev is None:
            return
        chk = (8.0, 10.0, 12.0)
        edges = [road_edges(bev, X) for X in chk]
        if not any(edges) or not getattr(self, "asphalt_ok", True) or not all(
                CURB_Y[0] <= -e[1] <= CURB_Y[1] for e in edges if e):
            return
        xs = [X for X, e in zip(chk, edges) if e]
        ys = [e[1] for e in edges if e]
        deg = min(2, len(xs) - 1)
        p = np.polyfit(xs, ys, deg)
        self.y_r = np.array([0.0, 0.0, float(np.asarray(p).reshape(-1)[0])]) if deg == 0 else (np.array([0.0, *p]) if deg == 1 else p)
        for side in (0, 1):
            if fits[side] is None:
                continue
            bad = False
            on_curb = True
            for X, e in zip(chk, edges):
                if e is None:
                    continue
                y = float(np.polyval(fits[side], X))
                yL, yR = e
                if (side == 0 and y > yL + OUT_M) or (side == 1 and y < yR - OUT_M):
                    bad = True
                    break
                if side == 1 and abs(y - yR) > CURB_M:
                    on_curb = False
            if bad or (side == 1 and on_curb and any(edges)):
                fits[side] = None
                confs[side] = 0.0
                self.fits[side] = None
                self.hold_conf[side] = 0.0

    def detect(self, img, occluders=()):
        """occluders: image boxes of tracked vehicles (previous frame). Their pixels are not lane evidence: the box is
        projected into the IPM by masking it before the warp (R5, lane_hold)."""
        fast = bool(C.OPTS.get("lane_fast"))
        if fast:
            white, yellow, _, _, _ = marking_masks(img)
            mask = ((white | yellow) * 255).astype(np.uint8)
            bev = cv2.warpPerspective(mask, D.M_IPM, (D.BEV_W, D.BEV_H), flags=cv2.INTER_NEAREST)
            self.cw_X, cw_rows = crosswalk.detect_rows(bev) if C.OPTS["crosswalk"] else (None, None)
            if self.cw_X is not None:
                band = np.convolve(cw_rows.astype(float), np.ones(21), "same") > 0
                bev[band] = 0
            c0L, c1L = int(D.metres_to_bev(0, 3.5)[0]), int(D.metres_to_bev(0, 0.3)[0])
            c0R, c1R = int(D.metres_to_bev(0, -0.3)[0]), int(D.metres_to_bev(0, -3.5)[0])
            confL = min(1.0, int((bev[:, c0L:c1L] > 0).sum()) / float(self.CONF_PIX))
            confR = min(1.0, int((bev[:, c0R:c1R] > 0).sum()) / float(self.CONF_PIX))
            self.conf = 0.5 * (confL + confR)
            self.center = np.zeros(3)
            self.fits, self.hold_conf, self.pair_w, self.vp_raw = [None, None], [confL, confR], None, None
            return self.center, self.conf, bev
        mask = binary_mask(img)
        hold = C.OPTS["lane_hold"]
        if hold:
            for x, y, w, h in occluders:
                mask[max(0, int(y) - 4): int(y + h) + 4, max(0, int(x) - 6): int(x + w) + 6] = 0
        bev = cv2.warpPerspective(mask, D.M_IPM, (D.BEV_W, D.BEV_H), flags=cv2.INTER_NEAREST)
        if C.OPTS.get("lane_ridge"):
            bev = bev * ridge_bev(img).astype(bev.dtype)
        self.cw_X, cw_rows = crosswalk.detect_rows(bev) if C.OPTS["crosswalk"] else (None, None)
        if self.cw_X is not None:                      # blank zebra rows (+-0.5 m) so stripes are not fitted as lane lines
            band = np.convolve(cw_rows.astype(float), np.ones(21), "same") > 0
            bev = bev.copy(); bev[band] = 0
        hist = (bev[D.BEV_H // 2:] > 0).sum(axis=0)
        bands = [(int(D.metres_to_bev(0, 3.5)[0]), int(D.metres_to_bev(0, 0.3)[0])),
                 (int(D.metres_to_bev(0, -0.3)[0]), int(D.metres_to_bev(0, -3.5)[0]))]
        need_vp = bool(C.OPTS.get("online_yh"))
        confs, fits, lines = [], [], []
        for side, (c0, c1) in enumerate(bands):
            xs = ys = np.array([], int)
            if self.fits[side] is not None:
                xs, ys = self._prior(bev, self.fits[side])
            if len(xs) < self.CONF_PIX // 3:
                xs, ys = self._sliding(bev, c0 + int(np.argmax(hist[c0:c1])))
            conf = min(1.0, len(xs) / self.CONF_PIX)
            fit = line = None; banned = False
            if conf > 0.2 and len(ys) and np.ptp(ys) > D.BEV_H / 3:
                X, Y = D.bev_to_metres(xs, ys)
                fit = np.polyfit(X, Y, 2)
                line = self._image_line(xs, ys, mask) if need_vp else None
                if C.OPTS.get("lane_band") and not band_ok(fit, side):
                    fit = line = None; conf = 0.0; banned = True   # out of band: not this lane's line (curb, crossing road)
            if fit is not None or banned:
                pass
            elif hold and self.fits[side] is not None and self.hold_conf[side] * self.HOLD_DECAY > 0.2:
                fit, conf = self.fits[side], self.hold_conf[side] * self.HOLD_DECAY    # too few valid pixels: hold prior fit
            else:
                conf = 0.0
            self.hold_conf[side] = conf
            self.fits[side] = fit
            fits.append(fit); confs.append(conf); lines.append(line)
        if C.OPTS.get("lane_asphalt"):
            self._apply_asphalt(img, fits, confs)
        vp_ok = False
        self.vp_raw = None
        if lines[0] is not None and lines[1] is not None:
            vy = self._vanishing_row(lines[0], lines[1])
            self.vp_raw = vy if abs(vy - C.CY) < 19.5 else None
            if abs(vy - C.CY) < 19.5:                      # plausibility gate (grid edge = failed fit)
                self.y_h = 0.5 * self.y_h + 0.5 * vy
                vp_ok = True
        if not vp_ok:
            self.y_h = 0.9 * self.y_h + 0.1 * C.CY          # no valid VP: relax to static calibration
        half = np.array([0, 0, C.LANE_W / 2])
        self.pair_w = None                                 # R16: two-line lane width at X 8 m (None: one line / rejected pair)
        if fits[0] is not None and fits[1] is not None:
            center = (fits[0] + fits[1]) / 2
            self.pair_w = float(np.polyval(fits[0] - fits[1], 8.0))
            # R7-5b lane_pair_chk: lane lines are parallel -> width checked over the near BEV (6/10/16 m), not only at 10 m.
            # A line locked onto an adjacent-lane car edge (steep parabola, re-fitted by _prior every frame) crossed the
            # 10 m check with the right width and pulled the centre 5 m sideways at 6 m (s9/s7 s503 ON lane departures).
            chk = (6.0, 10.0, 16.0) if C.OPTS["lane_pair_chk"] else (10.0,)
            if max(abs(np.polyval(fits[0] - fits[1], X) - C.LANE_W) for X in chk) > 1.0:
                k = int(confs[1] > confs[0])
                if C.OPTS["lane_pair_chk"] and self.center is not None:   # keep the side consistent with the last centre
                    cand = [fits[0] - half, fits[1] + half]
                    k = int(np.argmin([max(abs(np.polyval(c - self.center, X)) for X in chk) for c in cand]))
                    self.fits[1 - k], self.hold_conf[1 - k] = None, 0.0   # rejected line re-acquired by the sliding window
                center = fits[k] + (half if k else -half)
                self.pair_w = None
        elif fits[0] is not None:
            center = fits[0] - half
        elif fits[1] is not None:
            center = fits[1] + half
        else:
            center = None
        if center is None and C.OPTS.get("lane_asphalt") and getattr(self, "y_r", None) is not None:
            y8 = float(np.polyval(self.y_r, 8.0))            # only when the curb is the lane's right edge (no shoulder)
            if 1.0 <= -y8 <= 2.4:                            # half a lane (1.75 m) +- 0.7; a 3 m shoulder fails this
                center = self.y_r + half
                confs[1] = max(confs[1], 0.5)
        if center is None:
            self.conf = 0.0
        else:
            if hold and self.center is not None:                 # rate limit: |dY| <= MAX_DC at X = 6 and 14 m
                dc = center - self.center
                m = max(abs(np.polyval(dc, 6.0)), abs(np.polyval(dc, 14.0)))
                if m > self.MAX_DC:
                    center = self.center + dc * (self.MAX_DC / m)
            self.center, self.conf = center, (confs[0] + confs[1]) / 2
        return self.center, self.conf, bev
