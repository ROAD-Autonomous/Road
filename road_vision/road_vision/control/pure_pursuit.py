import math
import numpy as np
from .. import config as C

def lookahead_target(center_fit, v):
    """Lookahead on the camera-frame lane centre; returns point in rear-axle frame."""
    X_cam = float(np.clip(6.0 + 0.4 * v, 7.0, 14.0))
    return X_cam + C.CAM_FWD, float(np.polyval(center_fit, X_cam))

def steer(center_fit, v):
    """delta = atan(2 L sin(alpha) / Ld)."""
    Xr, Yr = lookahead_target(center_fit, v)
    alpha = math.atan2(Yr, Xr)
    Ld = math.hypot(Xr, Yr)
    return math.atan(2 * C.WHEELBASE * math.sin(alpha) / Ld)


class LaneMemory:
    """R11 (CARLA-only, OPTS["lane_mem"]): pure pursuit from the rear axle on REMEMBERED lane centre.
    The camera sees the road only from 6 m ahead of itself (~14 m ahead of the rear axle), so plain pure pursuit has a
    lookahead >= 13-16 m from the rear axle and cuts curves on entry and swings the rear axle wide on exit (kinematic
    replay eval/kin_replay.py). Here the near part of every lane fit (X_cam 6-12 m) is stored in a dead-reckoned
    odometry frame (speed + steering, kinematic bicycle on C.WHEELBASE); the bus then drives over the stored road and
    the lookahead can be short (Ld from the rear axle), including road that is already under the bus."""
    X_STORE = (8.0, 12.0)            # R12: near end 8 m (the quadratic fit is biased at its 6 m edge; replay 6 -> 8 m: R30 entry -1.52 -> -0.64)
    KEEP_BEHIND = 3.0
    JUMP_M, JUMP_HOLD = 0.5, 30      # R12 glitch guard, m / frames (1.5 s at 20 Hz)
    PAIR_GATE, JUMP_HOLD_W = False, 80   # R17 CARLA_OPTS lane_jump_w: after JUMP_HOLD a jumped fit is accepted only from a
                                     # lane-wide line pair, else rejected up to JUMP_HOLD_W frames (4 s), and with the road memory
                                     # used up the last memory steer (curvature) is held instead of steering on the raw fit
                                     # (CARLA R17 route_ppt t 69.25-70.6 s: one-line curb/planter fit est +1.6..2.1 vs gt 0.0 on a
                                     # left curve, accepted when the 1.5 s hold expired -> steer right into the curb)
    OUT_TAU = 0.0                    # R13 WIP (default off: tau 0.15/0.3 did not remove the sim phantoms): first-order low-pass on the output steer, s (0 = off). The planner's odometry
                                     # (mc ground motion, ped/occluder dead-reckoning) integrates the COMMANDED steer; an
                                     # unsmoothed memory steer jitters 2x more than pure pursuit and, with the sim's 100 ms
                                     # steering delay (noise ON), the odometry drifts -> mc residual -> phantom ped/occlusion

    def __init__(self, ld_min=11.0, ld_k=1.0, ld_max=16.0):
        self.ld_min, self.ld_k, self.ld_max = ld_min, ld_k, ld_max
        self.pose = (0.0, 0.0, 0.0)
        self.pts = []                                     # (x, y) odometry frame, in insertion (= road) order
        self.rej, self.last = 0, None
        self.out = None
        self.last_d = 0.0

    def _to_veh(self, p):
        x, y, h = self.pose
        dx, dy = p[0] - x, p[1] - y
        return dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)

    def update(self, center_fit, v, steer_prev, dt, pair_ok=False):
        x, y, h = self.pose
        self.pose = (x + v * math.cos(h) * dt, y + v * math.sin(h) * dt, h + v * math.tan(steer_prev) / C.WHEELBASE * dt)
        x, y, h = self.pose
        if center_fit is not None and self.JUMP_M and self.last is not None:
            # R12: a fit whose near end jumps > JUMP_M sideways from the last accepted fit (moved by odometry) is not
            # stored for up to JUMP_HOLD frames (one-line glitches: CARLA R11 t 21.5-23 s est - gt_cam ~ -1.4 m for 1.5 s)
            lf, (lx, ly, lh) = self.last
            Xc0 = self.X_STORE[0]
            Xr, Yr = Xc0 + C.CAM_FWD, float(np.polyval(center_fit, Xc0))
            wx, wy = x + Xr * math.cos(h) - Yr * math.sin(h), y + Xr * math.sin(h) + Yr * math.cos(h)
            dx, dy = wx - lx, wy - ly
            Xl, Yl = dx * math.cos(lh) + dy * math.sin(lh), -dx * math.sin(lh) + dy * math.cos(lh)
            hold = self.JUMP_HOLD_W if self.PAIR_GATE and not pair_ok else self.JUMP_HOLD
            if abs(Yl - float(np.polyval(lf, Xl - C.CAM_FWD))) > self.JUMP_M and self.rej < hold:
                self.rej += 1
                center_fit = None
            else:
                self.rej = 0
        if center_fit is not None:
            self.last = (np.asarray(center_fit, float), self.pose)
        if center_fit is not None:
            new = []
            for Xc in np.arange(self.X_STORE[0], self.X_STORE[1] + 1e-6, 1.0):
                Xr, Yr = Xc + C.CAM_FWD, float(np.polyval(center_fit, Xc))
                new.append((x + Xr * math.cos(h) - Yr * math.sin(h), y + Xr * math.sin(h) + Yr * math.cos(h)))
            # newest observation wins where it overlaps the stored road (drop stored points ahead of the new near end)
            keep = [p for p in self.pts if self._to_veh(p)[0] < self.X_STORE[0] + C.CAM_FWD]
            thin = []
            for p in keep:                                # ~0.5 m spacing along the remembered road
                if not thin or math.hypot(p[0] - thin[-1][0], p[1] - thin[-1][1]) >= 0.5:
                    thin.append(p)
            self.pts = thin + new
        self.pts = [p for p in self.pts if self._to_veh(p)[0] > -self.KEEP_BEHIND]

    def steer(self, center_fit, v, dt=0.05):
        d = self._steer_raw(center_fit, v)
        if self.OUT_TAU > 0:
            self.out = d if self.out is None else self.out + (d - self.out) * (1 - math.exp(-dt / self.OUT_TAU))
            return self.out
        return d

    def _steer_raw(self, center_fit, v):
        Ld = float(np.clip(self.ld_k * v, self.ld_min, self.ld_max))
        best = None
        for p in self.pts:
            Xr, Yr = self._to_veh(p)
            if Xr <= 0.5:
                continue
            err = abs(math.hypot(Xr, Yr) - Ld)
            if best is None or err < best[0]:
                best = (err, Xr, Yr)
        if best is None or best[0] > 2.0:
            if self.PAIR_GATE and self.rej > 0:
                return self.last_d
            return steer(center_fit, v) if center_fit is not None else 0.0
        _, Xr, Yr = best
        alpha = math.atan2(Yr, Xr)
        self.last_d = math.atan(2 * C.WHEELBASE * math.sin(alpha) / math.hypot(Xr, Yr))
        return self.last_d
