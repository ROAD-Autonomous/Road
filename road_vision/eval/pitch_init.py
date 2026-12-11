"""R8-33 measurement only: pitch_kf initialised from the lane vanishing point (single-frame absolute cue) instead of the
zero-mean prior. The first K frames' raw VP rows (lane.vp_raw, gated) give pitch samples p = atan((CY - vy) / F), fed to
the KF as absolute measurements (recursive batch fit; frame 1 sets th directly). Wraps the controller's PitchKF; no default or control path changes. 합성 시뮬, CARLA 미검증."""
import math, os
import numpy as np
from road_vision import config as C

INIT_K = int(os.environ.get("INIT_K", "0"))                 # 0 = off (R8-31/32 behaviour)
INIT_S = math.radians(float(os.environ.get("INIT_S_DEG", "0.1")))

class VPInitKF:
    def __init__(self, kf, lane, k=INIT_K, s=INIT_S):
        self.kf, self.lane, self.K, self.s = kf, lane, k, s
        self.n, self.samples, self.done = 0, [], False

    def step(self, d=None, tau=None):
        """Frame 1: th = VP pitch, th_dot from the prior (P0 = diag(s^2, (w*0.5 deg)^2)); frames 1..K: VP pitch also
        used as an absolute measurement (H = [1, 0], R = s^2), i.e. a recursive batch fit; afterwards the plain mc KF."""
        th = self.kf.step(d, tau)
        if self.done:
            return th
        self.n += 1
        vy = self.lane.vp_raw
        if vy is not None:
            z = math.atan((C.CY - vy) / C.F)
            kf = self.kf
            if not self.samples:
                kf.x = np.array([z, kf.x[1]]); kf.P = np.diag([self.s ** 2, (kf.w * math.radians(0.5)) ** 2])
            else:
                H = np.array([1.0, 0.0]); S_ = H @ kf.P @ H + self.s ** 2; K = kf.P @ H / S_
                kf.x = kf.x + K * (z - H @ kf.x); kf.P = (np.eye(2) - np.outer(K, H)) @ kf.P
            self.samples.append(z)
            th = float(kf.x[0])
        if self.n >= self.K:
            self.done = True
        return th
