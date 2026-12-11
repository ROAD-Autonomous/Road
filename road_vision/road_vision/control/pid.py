class PID:
    def __init__(self, kp, ki, kd, i_lim=2.0):
        self.kp, self.ki, self.kd, self.i_lim = kp, ki, kd, i_lim
        self.i, self.prev, self.prev_meas = 0.0, None, None

    def step(self, err, dt, meas=None):
        self.i = max(-self.i_lim, min(self.i_lim, self.i + err * dt))
        if meas is not None:
            d = 0.0 if self.prev_meas is None else max(-8.0, min(8.0, -(meas - self.prev_meas) / dt))
            self.prev_meas = meas
        else:
            d = 0.0 if self.prev is None else (err - self.prev) / dt
        self.prev = err
        return self.kp * err + self.ki * self.i + self.kd * d
