"""R8-17: absolute camera pitch from the mc relative-pitch measurements.
GroundMotion finds d = th(t) - th(t - tau) (current frame against the ~2.5 m reference, ref pitch taken as 0) by road
registration.  The pitch is modelled as a ~0.7 Hz oscillation (harmonic oscillator state [th, th_dot], zero mean, so the
absolute level is anchored at the static calibration and cannot drift); the measurement is linear in the current state:
th(t - tau) = e1' Phi(-tau) x(t)  ->  H = e1' (I - Phi(-tau)).  Without a baseline (standstill) the filter only predicts."""
import math
import numpy as np

def _phi(w, dt):
    c, s = math.cos(w * dt), math.sin(w * dt)
    return np.array([[c, s / w], [-w * s, c]])

class PitchKF:
    def __init__(self, hz=0.7, dt=0.05, amp0=math.radians(0.5), q=math.radians(0.02), r=math.radians(0.06)):
        self.w, self.dt = 2 * math.pi * hz, dt
        self.F = _phi(self.w, dt)
        self.x = np.zeros(2)
        self.P = np.diag([amp0 ** 2, (self.w * amp0) ** 2])
        self.Q = np.diag([q ** 2, (self.w * q) ** 2]) * dt
        self.R = r ** 2

    def step(self, d=None, tau=None):
        """Predict one frame; then, if a relative pitch d (rad) over lag tau (s) is given, update. Returns th (rad)."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        if d is not None and tau is not None and tau > 0:
            H = np.array([1.0, 0.0]) - _phi(self.w, -tau)[0]
            S = H @ self.P @ H + self.R
            K = self.P @ H / S
            self.x = self.x + K * (d - H @ self.x)
            self.P = (np.eye(2) - np.outer(K, H)) @ self.P
        return float(self.x[0])
