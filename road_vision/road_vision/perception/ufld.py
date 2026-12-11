"""R24 lane_model='ufld': Ultra-Fast-Lane-Detection v2 (Qin et al., TPAMI 2022, MIT licence; ONNX export from PINTO
model zoo 324) as the lane meter. Ego left/right lanes (row-anchor lanes 1, 2) -> image points -> flat-ground metres ->
2nd-order fits Y(X) in the camera frame, the same form as LaneDetector fits. Weights are not in git (385 MB):
models/ufldv2_culane_res18_320x1600.onnx (R25 default; culane r18 is the only variant that passed any offline check) or env
ROAD_UFLD_ONNX."""
import os
import numpy as np
import cv2
from .. import config as C

VARIANTS = {   # (input h, w, crop ratio, row anchors as a fraction of image height, row grid cells)
    "tusimple": (320, 800, 0.8, np.linspace(160, 710, 56) / 720.0, 100),
    "culane": (320, 1600, 0.6, np.linspace(0.42, 1.0, 72), 200),
}
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])
X_MIN, X_MAX, MIN_PTS = 5.0, 30.0, 6


def default_path():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.environ.get("ROAD_UFLD_ONNX", os.path.join(root, "models", "ufldv2_culane_res18_320x1600.onnx"))


class UFLD:
    def __init__(self, path=None, threads=4):
        import onnxruntime as ort
        path = path or default_path()
        self.var = "culane" if "culane" in os.path.basename(path) else "tusimple"
        o = ort.SessionOptions(); o.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])

    def lanes_px(self, img):
        """BGR image -> [left points, right points], each an (N, 2) array of (u, v) pixels (empty if not found)."""
        h_in, w_in, crop, anchors, cells = VARIANTS[self.var]
        H, W = img.shape[:2]
        x = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (w_in, int(round(h_in / crop))))[-h_in:]
        x = ((x.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        loc, _, ex, _ = self.sess.run(None, {"input": np.ascontiguousarray(x)})
        idx, valid = loc[0].argmax(0), ex[0].argmax(0)               # (anchors, lanes)
        out = []
        for lane in (1, 2):
            pts = []
            if valid[:, lane].sum() > len(anchors) / 4:
                for k in np.nonzero(valid[:, lane])[0]:
                    ii = np.arange(max(0, idx[k, lane] - 1), min(cells - 1, idx[k, lane] + 1) + 1)
                    p = np.exp(loc[0, ii, k, lane] - loc[0, ii, k, lane].max()); p /= p.sum()
                    pts.append((((p * ii).sum() + 0.5) / (cells - 1) * W, anchors[k] * H))
            out.append(np.array(pts, dtype=np.float64).reshape(-1, 2))
        return out

    def fits(self, img):
        """-> [left fit, right fit] (np.polyfit deg 2 of Y on X, metres, camera frame; None if too few ground points)."""
        res = []
        for pts in self.lanes_px(img):
            fit = None
            if len(pts):
                dv = pts[:, 1] - C.CY
                ok = dv > 1.0
                X = C.F * C.CAM_H / np.where(ok, dv, 1.0)
                Y = (C.CX - pts[:, 0]) * X / C.F
                sel = ok & (X >= X_MIN) & (X <= X_MAX)
                if sel.sum() >= MIN_PTS:
                    fit = np.polyfit(X[sel], Y[sel], 2)
            res.append(fit)
        return res


def ufld_gate(fl, fr):
    """UFLD's own pair check: both lines, width at X 8 m in 2.5-4.2 m, centre at X 8 m within 2.5 m. -> centre or None."""
    if fl is None or fr is None:
        return None
    c = (fl + fr) / 2
    if 2.5 <= float(np.polyval(fl - fr, 8.0)) <= 4.2 and abs(float(np.polyval(c, 8.0))) <= 2.5:
        return c
    return None


class Veto:
    """R24b/R25 lane_model='fit_ufld_veto': the classic fit drives; on a suspect fit (|est - previous output est| > JUMP_M,
    pair width at X 8 m outside 2.5-4.2 m, conf < CONF_MIN, no centre) UFLD is started on a background thread (R25: the
    synchronous call cost ~213 ms and 4-5.5 fps in CARLA R24v) unless one is still running or the last start was less
    than MIN_DT_S ago. The control loop never waits. A finished gated UFLD centre is used on suspect frames until HOLD_S
    after the image it was computed from; no usable UFLD -> the fit. Counters for frames.csv: n_trig (suspect frames),
    n_run (UFLD starts), n_used (frames that used UFLD), n_agree (finished UFLD centres within JUMP_M of the fit est at
    their image). Frames within HOLD_S of a suspect frame stay suspect (the fit that jumped may now be steady)."""
    JUMP_M, CONF_MIN, HOLD_S, MIN_DT_S = 0.8, 0.5, 0.5, 0.25   # 0.25 s = 5 frames at 20 Hz

    def __init__(self, model):
        import threading
        self.model, self.prev_est, self.held, self.held_t, self.last_t = model, None, None, -1e9, -1e9
        self.n, self.ms, self.n_trig, self.n_run, self.n_used, self.n_agree = 0, [], 0, 0, 0, 0
        self.called, self._job, self._lock, self.sus_t = False, None, threading.Lock(), -1e9

    def _work(self, img, t, est_fit):
        import time
        t0 = time.perf_counter()
        try:
            c = ufld_gate(*self.model.fits(img))
        except Exception:                                   # a failed call is no measurement
            c = None
        with self._lock:
            self.ms.append((time.perf_counter() - t0) * 1e3)
            if c is not None:
                self.held, self.held_t = c, t
                if est_fit is not None and abs(-float(np.polyval(c, 0.0)) - est_fit) <= self.JUMP_M:
                    self.n_agree += 1

    def wait(self):
        if self._job is not None:
            self._job.join()

    def step(self, img, center, conf, pair_w, t):
        import threading
        self.n += 1
        est = None if center is None else -float(np.polyval(center, 0.0))
        trig = (conf < self.CONF_MIN or center is None
                or (pair_w is not None and not 2.5 <= pair_w <= 4.2)
                or (est is not None and self.prev_est is not None and abs(est - self.prev_est) > self.JUMP_M))
        out, self.called = (center, conf), False
        if trig:
            self.n_trig += 1
            self.sus_t = t
        if trig or t - self.sus_t <= self.HOLD_S + 1e-9:      # a frame within HOLD_S of a suspect one stays suspect
            busy = self._job is not None and self._job.is_alive()
            if not busy and t - self.last_t >= self.MIN_DT_S - 1e-9:
                self._job = threading.Thread(target=self._work, args=(img.copy() if img is not None else None, t, est),
                                             daemon=True)
                self._job.start()
                self.last_t, self.n_run, self.called = t, self.n_run + 1, True
            with self._lock:
                held, held_t = self.held, self.held_t
            if held is not None and t - held_t <= self.HOLD_S + 1e-9:
                out = (held, 1.0)
                self.n_used += 1
        if out[0] is not None:
            self.prev_est = -float(np.polyval(out[0], 0.0))
        return out
