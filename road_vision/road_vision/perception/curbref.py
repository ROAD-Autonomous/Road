"""R28-prep lat_ref='curb': right road boundary (YOLOP d_R at X 10 m) as the lateral reference when the lane fit is steady
and wrong on curves (research/CURVE_REF.md; offline eval/curb_ref_eval.py, reports/R15.md 17)."""
from collections import deque
import numpy as np


class CurbRef:
    """lat_ref='curb' state: e_curb = d_R(10) - W; distrust est after n consecutive frames with |est - e_curb| > gap
    (est missing counts), trust it again after n frames within 1.0 m. Off (reference = est) outside LANE, within enter_m of
    a turn hint, with no d_R, or with d_R > W + d_max_extra (junction mouths / wide roads / adjacent lane, R25: 5-8 m).
    A visible yellow centre line that agrees with est (|e_yel - est| <= 1.0) vetoes the switch. W (and the yellow offset)
    are learned online as running medians of d_R - est / y8 + est on GT-free good frames (LANE, no hint, conf >= 0.9,
    |est| <= 0.4, d_R <= 3.5); the prior W0 = 3.01 m (research/CURVE_REF.md) is used until 50 samples."""
    W_MIN, W_MAX = 2.5, 3.5

    def __init__(self, n=5, w0=3.01, gap=1.5, d_max_extra=2.0, enter_m=40.0, yoff0=5.25, learn=True):
        self.learn = learn
        self.n, self.gap, self.dx, self.enter = n, gap, d_max_extra, enter_m
        self.wbuf, self.w0, self.ybuf, self.yoff0 = deque(maxlen=400), w0, deque(maxlen=400), yoff0
        self.cnt, self.ok_cnt, self.on = 0, 0, False

    @property
    def W(self):
        w = float(np.median(self.wbuf)) if len(self.wbuf) >= 50 else self.w0
        return min(max(w, self.W_MIN), self.W_MAX)          # R28: clamp (Elon: online + [2.5, 3.5])

    @property
    def yoff(self):
        return float(np.median(self.ybuf)) if len(self.ybuf) >= 50 else self.yoff0

    def step(self, js, est, conf, d10, nav_d, y8):
        near = nav_d is not None and -10.0 < nav_d <= self.enter
        if self.learn and js == "LANE" and not near and est is not None and conf >= 0.9 and abs(est) <= 0.4:
            if d10 is not None and d10 <= 3.5:
                self.wbuf.append(d10 - est)
            if y8 is not None:
                self.ybuf.append(y8 + est)
        W = self.W
        usable = js == "LANE" and not near and d10 is not None and d10 <= W + self.dx
        if not usable:
            self.cnt = self.ok_cnt = 0
            self.on = False
            return est, False, None
        ec = d10 - W
        ey = None if y8 is None else self.yoff - y8
        dis = est is None or abs(est - ec) > self.gap
        if dis and ey is not None and est is not None and abs(ey - est) <= 1.0:   # yellow agrees with est: keep est
            dis = False
        self.cnt = self.cnt + 1 if dis else 0
        self.ok_cnt = self.ok_cnt + 1 if (est is not None and abs(est - ec) < 1.0) else 0
        if self.cnt >= self.n:
            self.on = True
        elif self.ok_cnt >= self.n:
            self.on = False
        return (ec if self.on else est), self.on, ec
