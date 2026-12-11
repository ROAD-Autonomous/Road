"""R29 lat_filter: one always-on Kalman filter over x = [e, psi, W] in the lane frame, in every junction state.
  e    camera lateral offset from the lane centre (m, same sign as est: + left, - right)
  psi  bus heading minus lane heading (rad, + left, same sign as the odometry yaw jpsi: jpsi_deg and gt_yaw_deg are
       left + in the dumps, corr 0.96-0.99; R30 fixed the R29 sign, which predicted a left yaw as a right drift)
  W    right road edge (YOLOP d_R at X 10 m) minus e: a filter state instead of the R28 running median
Predict: e += v dt sin(psi); psi += d(jpsi) (odometry) with a TAU_PSI decay (the road follows the bus heading in the long
run: a high-pass of the odometry yaw); in TURN the lane frame turns with the bus (no yaw input, larger e noise).
Update (each gated by NIS <= GATE, Mahalanobis): lane fit est (H [1,0,0], sd by conf), d_R(10) (H [1,0,1]), left yellow
line y8 (y8 = YOFF - e, H [-1,0,0]). A cue is never switched off by a state flag, only rejected by the gate. Two re-arm
rules: d_R rejected for N_W frames while est is accepted -> W variance re-opened (road edge moved: R28 shows d_R - gt
2.6-2.9 m on some blocks, 4.0-4.4 m on others); est rejected for N_E frames with no other cue accepted -> e variance
re-opened (the filter must not lock itself out after a turn). Offline / CARLA 미검증 (reports/R15.md 18).

R30/R31 (LatFilter(r31=True), CARLA_OPTS lf_r31, which replaced R30's lf_r30; reports/R15.md 19, 20):
  lane association: the yellow centre line lies a fixed distance left of the ego lane centre, YOFF in {1.75 (own left
    line), 5.25 (one lane over)}, learned online. est is rejected when y8 + est is off the band (a whole-lane misfit;
    R31: never shifted) or when the fit's pair width is outside [2.8, 4.2]. A yellow line right of the bus (down to
    Y_RIGHT_MIN = -3.5 m) is used.
  W is updated only on clean LANE frames (LANE, conf >= 0.9, association ok); elsewhere every update is a consider update
    that keeps W and its variance.
  TURN: no lateral updates and no output; after TURN, e is re-initialised from the first est with conf >= 0.5.
  Edge outvotes est (R31): d_R rejected for N_W frames while est is accepted and no yellow confirms est -> e variance is
    re-opened (the R29 rule re-opened W instead, which let a lane-shifted est drag W along: R30 bus-stop zone)."""
import math
from collections import deque

YOFF = 5.25                       # y8 + e on R28 LANE frames: median 5.25 (p25 4.69, p75 5.34)
GATE = 9.0                        # NIS (1 dof) 3 sigma
SD_D, SD_Y = 0.6, 0.5
Q_E, Q_W = 0.15, 0.02             # m / sqrt(s)
K_SIG = 0.01                      # road curvature sigma (1/m) as heading process noise
TAU_PSI, PSI_MAX = 3.0, 0.5       # s, rad
Q_E_TURN = 0.5
N_W, N_E = 20, 40
TAU_REJ, SD_REJ = 2.0, 1.5        # s, m
W_MIN, W_MAX = 2.3, 4.8           # R28 d_R(10) - gt on LANE frames: modes 2.6-2.9 and 4.0-4.4 m
LANE_W, YBANDS, Y_TOL = 3.5, (1.75, 5.25), 0.9          # R30 association
PAIR_OK = (2.8, 4.2)
Y_RIGHT_MIN = -3.5                # R30: raw yellow down to 3.5 m right of the bus is kept (R27 plaza grass reached -7)
YB_N, YB_MIN, YB_FRAC = 80, 20, 0.6                     # band learner window, minimum samples, majority to switch
LH_R_E, LH_R_PSI = 0.3, 0.03      # R35 lat_head=cnn: R floors (m, rad) for the learned head; R = max(floor, head sd)
LH_REOPEN = 4.0                   # R36 lat_head_gate: e variance added before a forced head update (m^2, as the N_E re-open)


def lh_gated(self_, est, cnn):
    """R36 lat_head_gate (self_.lh_gate m, 0 = off): True when the lane fit est and the head's e disagree by more than the
    gate. Then est is not used this frame and the head's e update is forced (cnn_meas force=True)."""
    g = getattr(self_, "lh_gate", 0.0) or 0.0
    return bool(g > 0 and cnn is not None and est is not None and abs(float(est) - float(cnn["e"])) > g)


def cnn_meas(self_, cnn, freeze_w, r_e=LH_R_E, r_psi=LH_R_PSI, force=False):
    """R35: the learned head (perception/lathead.py) as two more measurements: e (H [1,0,0]) and psi (H [0,1,0]), each
    with R = max(floor, the head's own Laplace sd). R36 force: a head e rejected by the NIS gate re-opens the e variance
    and is applied (the fit disagreed with the head by more than lat_head_gate). -> accepted bitmask (8 e, 16 psi)."""
    acc = 0
    if cnn is None:
        return acc
    r = max(float(cnn.get("r_e", r_e)), float(cnn["sd_e"]))
    ok = self_._update([1, 0, 0], float(cnn["e"]), r, freeze_w)
    if not ok and force:
        self_.P[0][0] += LH_REOPEN
        ok = self_._update([1, 0, 0], float(cnn["e"]), r, freeze_w)
    if ok:
        acc |= 8
    self_.nis_lh = self_.last_nis
    if cnn.get("psi") is not None:
        r = max(float(cnn.get("r_psi", r_psi)), float(cnn["sd_psi"]))
        if self_._update([0, 1, 0], float(cnn["psi"]), r, freeze_w):
            acc |= 16
    return acc


def assoc(est, y8, yoff, pair_w=None):
    """R30 lane association. -> (est_corr or None, code): 0 no yellow (unchecked), 1 ok, 2 shifted +LANE_W k (est was
    too far right), 3 shifted -LANE_W k, 4 rejected (no whole-lane shift fits), 5 rejected by the pair width."""
    if est is None:
        return None, 0
    if pair_w is not None and not PAIR_OK[0] <= pair_w <= PAIR_OK[1]:
        return None, 5
    if y8 is None:
        return est, 0
    a = y8 + est
    k = min((-2, -1, 0, 1, 2), key=lambda k: abs(a + k * LANE_W - yoff))
    if abs(a + k * LANE_W - yoff) > Y_TOL:
        return None, 4
    return est + k * LANE_W, (1 if k == 0 else (2 if k > 0 else 3))


def sd_est(conf):
    return 0.35 if conf >= 0.9 else (0.7 if conf >= 0.5 else 1.5)


class LatFilter:
    def __init__(self, w0=3.5, sd_w0=0.8, r31=False, edge_e=True):
        self.r31, self.edge_e, self.lock = r31, edge_e, False
        self.lh_gate, self.lhg = 0.0, 0                     # R36 lat_head_gate (m, 0 = off) / gated this frame
        self.yb = deque(maxlen=YB_N)                        # R30: y8 + est on clean frames, snapped to a band
        self.yoff = YOFF
        self.reset_pending, self.prev_js = False, None
        self.code, self.nis = 0, [None, None, None]
        self.x = None
        self.P = None
        self.w0, self.sd_w0 = w0, sd_w0
        self.rej_d = self.acc_e_in_rej_d = self.rej_e = self.quiet = 0
        self.acc = 0                                        # bitmask of accepted cues this frame: 1 est, 2 d_R, 4 yellow
        self.rej = 0.0                                      # EMA (TAU_REJ) of "a present cue was rejected this frame"

    def _init(self, e):
        self.x = [e, 0.0, self.w0]
        self.P = [[1.0, 0, 0], [0, 0.05 ** 2, 0], [0, 0, self.sd_w0 ** 2]]

    def predict(self, v, dpsi, dt, js="LANE"):
        if self.x is None:
            return
        e, psi, W = self.x
        s, c = math.sin(psi), math.cos(psi)
        a = max(0.0, 1.0 - dt / TAU_PSI)
        turn = js == "TURN"
        psi_n = min(max(a * psi + (0.0 if turn else dpsi), -PSI_MAX), PSI_MAX)
        self.x = [e + v * dt * s, psi_n, W]
        F = [[1, v * dt * c, 0], [0, a, 0], [0, 0, 1]]
        P = self.P
        FP = [[sum(F[i][k] * P[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        P = [[sum(FP[i][k] * F[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
        ks = K_SIG * v * dt
        P[0][0] += (Q_E_TURN if turn else Q_E) ** 2 * dt
        P[1][1] += ks * ks
        P[2][2] += Q_W ** 2 * dt
        self.P = P

    def _update(self, H, z, r, freeze_w=False):
        P, x = self.P, self.x
        PH = [sum(P[i][k] * H[k] for k in range(3)) for i in range(3)]
        S = sum(H[i] * PH[i] for i in range(3)) + r * r
        y = z - sum(H[i] * x[i] for i in range(3))
        self.last_nis = y * y / S
        if y * y / S > GATE:
            return False
        K = [PH[i] / S for i in range(3)]
        if freeze_w:                                            # R30 Schmidt (consider) update: W keeps value and variance
            K[2] = 0.0
        self.x = [x[i] + K[i] * y for i in range(3)]
        self.x[2] = min(max(self.x[2], W_MIN), W_MAX)
        self.P = [[P[i][j] - K[i] * PH[j] - PH[i] * K[j] + K[i] * K[j] * S for j in range(3)] for i in range(3)]
        return True

    def step(self, v, dpsi, dt, js, est, conf, d10, y8, pair_w=None, cnn=None):
        """One frame. -> (e, sd_e, psi, W, acc). r31: y8 is the raw yellow y8 (not yellow_left). cnn: R35 learned head
        dict(e, sd_e, psi, sd_psi[, r_e, r_psi]) or None (lat_head off); not used in TURN."""
        if self.r31:
            return self._step31(v, dpsi, dt, js, est, conf, d10, y8, pair_w, cnn)
        self.lhg = int(js != "TURN" and lh_gated(self, est if (est is not None and conf >= 0.3) else None, cnn))
        if self.lhg:
            est = None                                               # R36: the fit may not outvote the head
        if self.x is None:
            if est is None or conf < 0.5:
                if not self.lhg:
                    return None, None, None, None, 0
                est, conf = float(cnn["e"]), 1.0                     # R36: start from the head
                self._init(est); est = None
            else:
                self._init(est)
        self.predict(v, dpsi, dt, js)
        acc = 0
        n_in = (est is not None and conf >= 0.3) + (d10 is not None) + (y8 is not None)
        if est is not None and conf >= 0.3:
            ok = self._update([1, 0, 0], est, sd_est(conf))
            acc |= 1 if ok else 0
            self.rej_e = 0 if ok else self.rej_e + 1
        if d10 is not None:
            ok = self._update([1, 0, 1], d10, SD_D)
            acc |= 2 if ok else 0
            if ok:
                self.rej_d = self.acc_e_in_rej_d = 0
            else:
                self.rej_d += 1
                self.acc_e_in_rej_d += acc & 1
                if self.rej_d >= N_W and self.acc_e_in_rej_d >= N_W * 3 // 4:
                    self.P[2][2] = max(self.P[2][2], 1.0)            # road edge moved: re-learn W
                    self.rej_d = self.acc_e_in_rej_d = 0
        if y8 is not None:
            acc |= 4 if self._update([-1, 0, 0], y8 - YOFF, SD_Y) else 0
        if js != "TURN":
            acc |= cnn_meas(self, cnn, False, force=bool(self.lhg))
        self.quiet = 0 if acc else self.quiet + 1
        if self.rej_e >= N_E and self.quiet >= N_E:
            self.P[0][0] += 4.0                                      # nothing agrees for 2 s: let est back in
            self.rej_e = 0
        self.acc = acc
        n_ok = bin(acc).count("1")
        a = min(1.0, dt / TAU_REJ)
        self.rej += a * ((1.0 if n_ok < n_in or n_in == 0 else 0.0) - self.rej)
        return self.x[0], self.sd(), self.x[1], self.x[2], acc

    def _upd_e(self, z, r, H, freeze_w=False):
        ok = self._update(H, z, r, freeze_w)
        return ok, self.last_nis

    def _step31(self, v, dpsi, dt, js, est, conf, d10, y8, pair_w, cnn=None):
        if y8 is not None and y8 < Y_RIGHT_MIN:
            y8 = None
        ec, code = assoc(est, y8, self.yoff, pair_w)
        if code in (2, 3):                                     # R31: the association only rejects (a whole-lane misfit)
            ec = None
        self.code, self.nis = code, [None, None, None]
        clean = js == "LANE" and conf >= 0.9 and code in (0, 1)
        if js == "LANE" and conf >= 0.9 and y8 is not None and est is not None and abs(est) <= 0.6:   # band learner (raw)
            a = y8 + est
            self.yb.append(min(YBANDS, key=lambda b: abs(a - b)))
            if len(self.yb) >= YB_MIN:
                for b in YBANDS:
                    if b != self.yoff and sum(x == b for x in self.yb) >= YB_FRAC * len(self.yb):
                        self.yoff = b
        if self.prev_js == "TURN" and js != "TURN":
            self.reset_pending = True
        self.prev_js = js
        self.lhg = int(js != "TURN" and lh_gated(self, est if (est is not None and conf >= 0.3) else None, cnn))
        if self.lhg:                                           # R36: the fit may not outvote the head this frame
            ec = None
        e0 = float(cnn["e"]) if self.lhg else est              # (re-)init from the head when the fit disagrees
        if self.x is None or (self.reset_pending and e0 is not None and (conf >= 0.5 or self.lhg)):   # R31: reset not gated by yellow
            if e0 is None or (conf < 0.5 and not self.lhg):
                return (None,) * 4 + (0,) if self.x is None else (self.x[0], self.sd(), self.x[1], self.x[2], 0)
            w = self.x[2] if self.x is not None else self.w0
            pw = self.P[2][2] if self.P is not None else self.sd_w0 ** 2
            self._init(e0)
            self.x[2], self.P[2][2] = w, pw
            self.P[0][0] = (max(float(cnn["sd_e"]), LH_R_E) if self.lhg else sd_est(conf)) ** 2
            self.reset_pending = False
        self.predict(v, dpsi, dt, js)
        acc = 0
        if js == "TURN" or self.reset_pending:
            self.acc = 0
            return None, None, self.x[1], self.x[2], 0
        n_in = (est is not None and conf >= 0.3) + (d10 is not None) + (y8 is not None)
        if self.lock and (code == 1 or d10 is None or (ec is not None and abs(ec - self.x[0]) < 1.0)):
            self.lock = False                                  # est confirmed by yellow / agrees again / no edge
        if self.lock:
            ec = None
        if ec is not None and conf >= 0.3:
            ok, self.nis[0] = self._upd_e(ec, sd_est(conf), [1, 0, 0], not clean)
            acc |= 1 if ok else 0
            self.rej_e = 0 if ok else self.rej_e + 1
        if d10 is not None:
            ok, self.nis[1] = self._upd_e(d10, SD_D, [1, 0, 1], not clean)
            acc |= 2 if ok else 0
            if ok:
                self.rej_d = 0
            elif self.edge_e and acc & 1 and code != 1:        # R31: edge vs est with no yellow confirming est: after N_W
                self.rej_d += 1                                #   frames est is locked out and e re-opened (W kept)
                if self.rej_d >= N_W:
                    self.P[0][0] += 4.0
                    self.rej_d, self.lock = 0, True
                    ok, self.nis[1] = self._upd_e(d10, SD_D, [1, 0, 1], True)   # e moves to the edge now
                    acc = (acc & ~1) | (2 if ok else 0)
        if y8 is not None:
            ok, self.nis[2] = self._upd_e(y8 - self.yoff, SD_Y, [-1, 0, 0], not clean)
            acc |= 4 if ok else 0
        acc |= cnn_meas(self, cnn, not clean, force=bool(self.lhg))   # R35 (TURN returned above); R36 gate
        self.quiet = 0 if acc else self.quiet + 1
        if self.rej_e >= N_E and self.quiet >= N_E:
            self.P[0][0] += 4.0
            self.rej_e = 0
        self.acc = acc
        n_ok = bin(acc).count("1")
        a = min(1.0, dt / TAU_REJ)
        self.rej += a * ((1.0 if n_ok < n_in or n_in == 0 else 0.0) - self.rej)
        return self.x[0], self.sd(), self.x[1], self.x[2], acc

    def sd(self):
        """Lateral uncertainty for the speed cap: filter sigma, widened by the recent cue-rejection rate (a filter that
        keeps rejecting what it sees, or sees nothing, is not trusted even when its own P is small)."""
        return math.sqrt(max(self.P[0][0], 0.0) + (SD_REJ * self.rej) ** 2)


def v_cap(sd, v_hi=8.0, v_lo=3.0, sd_lo=0.8, sd_hi=1.6):
    """Variance-driven speed cap (None = no cap)."""
    if sd is None or sd <= sd_lo:
        return None
    return max(v_lo, v_hi - (v_hi - v_lo) * (sd - sd_lo) / (sd_hi - sd_lo))
