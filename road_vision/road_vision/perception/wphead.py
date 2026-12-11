"""M5/M6 command-conditioned waypoint head, runtime side (CARLA_OPTS wp_head='off'|'shadow'|'active'; CARLA 미검증).
Camera image (72x224 via lathead.preprocess) + speed v (m/s) + cmd ('L'|'S'|'R') + t_stop (s) -> 8 future points (0.5..4.0 s)
in the camera-point bus frame (x forward, y LEFT, metres), plus Pure Pursuit steering from rear axle."""
import json
import math
import os
import time
import numpy as np

from .. import config as C
from . import lathead

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = os.path.join(ROOT, "models", "wp_head.onnx")
CMDS = ("L", "S", "R")


class WPHeadONNX:
    """ONNX Runtime wrapper for M2/HYBRID WPHead (models/wp_head.onnx or wp_head_aux.onnx)."""

    def __init__(self, path=None, threads=2):
        import onnxruntime as ort
        path = path or DEFAULT_MODEL
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"wp_head needs an exported ONNX model at {path}")
        sp = lathead.spec_path(path)
        meta = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}
        spec = meta.get("spec", meta)
        self.spec = dict(lathead.SPEC_DEFAULT, **{k: spec[k] for k in lathead.SPEC_DEFAULT if k in spec})
        o = ort.SessionOptions()
        o.intra_op_num_threads = max(1, int(threads))
        o.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.out_names = [x.name for x in self.sess.get_outputs()]
        self.path = path
        self.ms = None

    def __call__(self, img_bgr, v, cmd="S", t_stop=0.0):
        t0 = time.perf_counter()
        x = lathead.preprocess(img_bgr, self.spec)[None]
        c = cmd if cmd in CMDS else "S"
        oh = np.zeros((1, len(CMDS)), np.float32)
        oh[0, CMDS.index(c)] = 1.0
        v_arr = np.array([float(v)], np.float32)
        ts_arr = np.array([float(np.clip(t_stop, 0.0, 30.0))], np.float32)
        outs = self.sess.run(None, {"img": x, "v": v_arr, "cmd": oh, "t_stop": ts_arr})
        self.ms = (time.perf_counter() - t0) * 1000.0
        by_name = dict(zip(self.out_names, outs))
        mu = by_name.get("mu", outs[0])[0].astype(float)
        b = by_name.get("b", outs[1])[0].astype(float)
        seg = by_name["seg"][0].astype(float) if "seg" in by_name else (outs[2][0].astype(float) if len(outs) > 2 and "lat_mu" not in by_name else None)
        lat = None
        if "lat_mu" in by_name and "lat_b" in by_name:
            lmu = by_name["lat_mu"][0].astype(float)
            lsd = np.sqrt(2.0) * by_name["lat_b"][0].astype(float)
            lat = dict(e=float(lmu[0]), psi=float(lmu[1]), W=float(lmu[2]),
                       sd_e=float(lsd[0]), sd_psi=float(lsd[1]), sd_W=float(lsd[2]))
        return dict(mu=mu, b=b, seg=seg, lat=lat, ms=self.ms, cmd=c)


def wp_pure_pursuit(mu, v, ld_min=3.5, ld_k=0.5, ld_max=9.5, max_steer_l=0.46, max_steer_r=0.46):
    """Camera-frame future waypoints (K, 2) [forward, LEFT] -> rigid-body rear-axle steering angle (rad, LEFT +)."""
    pts = np.asarray(mu, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
        return 0.0
    if not np.all(np.isfinite(pts)):
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) == 0:
            return 0.0
    # Cumulative arc length from camera origin (0, 0)
    prev = np.vstack([np.zeros((1, 2), dtype=float), pts[:-1]])
    ds = np.hypot(pts[:, 0] - prev[:, 0], pts[:, 1] - prev[:, 1])
    cum = np.cumsum(ds)
    ld_cam = float(np.clip(3.0 + ld_k * float(v), ld_min, ld_max))
    if cum[-1] <= 1e-3:
        x_c, y_c = float(pts[-1, 0]), float(pts[-1, 1])
    elif ld_cam >= cum[-1]:
        x_c, y_c = float(pts[-1, 0]), float(pts[-1, 1])
    else:
        idx = int(np.searchsorted(cum, ld_cam))
        c0 = 0.0 if idx == 0 else float(cum[idx - 1])
        p0 = np.zeros(2, dtype=float) if idx == 0 else pts[idx - 1]
        p1 = pts[idx]
        denom = max(float(cum[idx]) - c0, 1e-6)
        alpha_seg = float(np.clip((ld_cam - c0) / denom, 0.0, 1.0))
        p = p0 + alpha_seg * (p1 - p0)
        x_c, y_c = float(p[0]), float(p[1])
    if x_c <= 0.3:
        return 0.0
    denom = x_c * (C.CAM_FWD + 0.5 * x_c)
    if denom <= 1e-3:
        return 0.0
    kappa = y_c / denom
    delta = math.atan(C.WHEELBASE * kappa)
    return float(np.clip(delta, -max_steer_r, max_steer_l))
