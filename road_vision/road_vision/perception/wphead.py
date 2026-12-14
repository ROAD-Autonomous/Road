"""M5/M6 command-conditioned waypoint head, runtime side (CARLA_OPTS wp_head='off'|'shadow'|'active').
Camera image (72x224 via lathead.preprocess) + speed v (m/s) + cmd ('L'|'S'|'R') + t_stop (s) -> 8 future points (0.5..4.0 s)
in the camera-point bus frame (x forward, y LEFT, metres), plus Pure Pursuit steering from rear axle.
Also auto-detects optional multi-task outputs from wp_head_aux.onnx:
  - aux_seg (or legacy 'seg'): (N, C, H_seg, W_seg) [drivable, lane_line (, yellow_center)] covering cropped bottom ROI
  - lat_mu / lat_b: unified lateral pose [e, psi, W] + Laplace scale b (skips separate lathead_r18_rcv.onnx when present).
100% backward-compatible with wp_head_v2.onnx."""
import json
import math
import os
import time
import cv2
import numpy as np

from .. import config as C
from . import distance as D
from . import lathead

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = os.path.join(ROOT, "models", "wp_head.onnx")
AUTO_CANDIDATES = ("models/wp_head_aux.onnx", "models/wp_head_v2.onnx", "models/wp_head.onnx")
CMDS = ("L", "S", "R")


def resolve_model_path(path=None):
    """Resolve wp_head model path. 'auto' prefers wp_head_aux.onnx -> wp_head_v2.onnx -> wp_head.onnx."""
    if path == "auto":
        for cand in AUTO_CANDIDATES:
            full = os.path.join(ROOT, cand)
            if os.path.exists(full):
                return full
        return DEFAULT_MODEL
    p = path or DEFAULT_MODEL
    if not os.path.isabs(p):
        p = os.path.join(ROOT, p)
    return p


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float32), -20.0, 20.0)))


def aux_seg_to_full_mask(seg_ch, img_hw=(C.IMG_H, C.IMG_W), crop_top=0.45, thr=0.5):
    """Map a single (H_seg, W_seg) probability channel covering [y0:H, 0:W] to a full (H, W) bool mask."""
    H, W = int(img_hw[0]), int(img_hw[1])
    y0 = max(0, min(H - 1, int(round(H * float(crop_top)))))
    ch = np.asarray(seg_ch, dtype=np.float32)
    if ch.ndim != 2 or ch.size == 0:
        return np.zeros((H, W), dtype=bool)
    roi = cv2.resize(ch, (W, H - y0), interpolation=cv2.INTER_LINEAR)
    mask = np.zeros((H, W), dtype=bool)
    mask[y0:, :] = roi >= float(thr)
    return mask


def aux_seg_drivable_mask(aux_seg, img_hw=(C.IMG_H, C.IMG_W), crop_top=0.45, thr=0.5):
    """Extract channel 0 (drivable road surface) from aux_seg (C, H_seg, W_seg) as a full (H, W) bool mask."""
    seg = np.asarray(aux_seg, dtype=np.float32)
    if seg.ndim != 3 or seg.shape[0] < 1:
        return None
    return aux_seg_to_full_mask(seg[0], img_hw=img_hw, crop_top=crop_top, thr=thr)


def aux_seg_yellow_mask(aux_seg, img_hw=(C.IMG_H, C.IMG_W), crop_top=0.45, thr=0.45, img_bgr=None):
    """Extract yellow center-line mask from aux_seg as a full (H, W) bool mask.
    - 3-ch [drivable, lane_line, yellow_center]: uses ch 2 directly (zero HLS dependency!).
    - 2-ch [drivable, lane_line]: intersects ch 1 with a wide weather/night-tolerant warm-yellow chromaticity gate
      (R > B + 10 and G > B + 6), rejecting white lane markings without brittle HLS saturation/lightness thresholds."""
    seg = np.asarray(aux_seg, dtype=np.float32)
    if seg.ndim != 3 or seg.shape[0] < 2:
        return None
    if seg.shape[0] >= 3:
        return aux_seg_to_full_mask(seg[2], img_hw=img_hw, crop_top=crop_top, thr=thr)
    lane_m = aux_seg_to_full_mask(seg[1], img_hw=img_hw, crop_top=crop_top, thr=thr)
    if img_bgr is None or img_bgr.shape[:2] != (int(img_hw[0]), int(img_hw[1])):
        return lane_m
    b = img_bgr[..., 0].astype(np.int16)
    g = img_bgr[..., 1].astype(np.int16)
    r = img_bgr[..., 2].astype(np.int16)
    warm = (r - b >= 10) & (g - b >= 6) & (r >= 35)
    return lane_m & warm


def aux_seg_lane_conf(aux_seg, img_hw=(C.IMG_H, C.IMG_W), crop_top=0.45, thr=0.50):
    """Compute a weather/night-invariant longitudinal lane-marking confidence in [0, 1] from aux_seg ch 1 (lane_line).
    Blanks transverse crosswalk stripes and stop-bars in BEV so intersection floors drop cleanly below JunctionDetector's
    CONF_LO (0.5) even at left-only T-junctions (e.g. s=274.9m) where right curb stays narrow."""
    seg = np.asarray(aux_seg, dtype=np.float32)
    if seg.ndim != 3 or seg.shape[0] < 2:
        return None
    from . import crosswalk
    lane_u8 = (aux_seg_to_full_mask(seg[1], img_hw=img_hw, crop_top=crop_top, thr=thr).astype(np.uint8) * 255)
    bev = cv2.warpPerspective(lane_u8, D.M_IPM, (D.BEV_W, D.BEV_H), flags=cv2.INTER_NEAREST)
    cw_x, cw_rows = crosswalk.detect_rows(bev)
    if cw_x is not None:
        band = np.convolve(cw_rows.astype(float), np.ones(25), "same") > 0
        bev[band] = 0
    row_fill = (bev > 0).mean(axis=1)
    if (row_fill > 0.35).any():
        trans = np.convolve((row_fill > 0.35).astype(float), np.ones(15), "same") > 0
        bev[trans] = 0
    c0L, c1L = int(D.metres_to_bev(0, 3.5)[0]), int(D.metres_to_bev(0, 0.3)[0])
    c0R, c1R = int(D.metres_to_bev(0, -0.3)[0]), int(D.metres_to_bev(0, -3.5)[0])
    sl = slice(int((D.X_FAR - 18.0) / D.MPP), int((D.X_FAR - 6.0) / D.MPP))
    subL = bev[sl, c0L:c1L] > 0
    subR = bev[sl, c0R:c1R] > 0
    okL = float((subL.any(axis=1) & (subL.mean(axis=1) < 0.50)).mean())
    okR = float((subR.any(axis=1) & (subR.mean(axis=1) < 0.50)).mean())
    return max(okL, okR)


class WPHeadONNX:
    """ONNX Runtime wrapper for WPHead (models/wp_head.onnx, wp_head_v2.onnx, or wp_head_aux.onnx)."""

    def __init__(self, path=None, threads=2):
        import onnxruntime as ort
        path = resolve_model_path(path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"wp_head needs an exported ONNX model at {path}")
        sp = lathead.spec_path(path)
        meta = json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}
        spec = meta.get("spec", meta)
        self.meta = meta
        self.spec = dict(lathead.SPEC_DEFAULT, **{k: spec[k] for k in lathead.SPEC_DEFAULT if k in spec})
        for extra in ("clahe", "clahe_clip", "clahe_grid"):
            if extra in spec:
                self.spec[extra] = spec[extra]
        self.seg_is_logits = bool(meta.get("seg_is_logits", False))
        self.seg_channels = tuple(meta.get("seg_channels", ()))
        self.seg_full_frame = bool(meta.get("seg_full_frame", False))
        o = ort.SessionOptions()
        o.intra_op_num_threads = max(1, int(threads))
        o.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.in_names = {x.name for x in self.sess.get_inputs()}
        self.out_names = [x.name for x in self.sess.get_outputs()]
        self.has_aux_seg = ("aux_seg" in self.out_names) or ("seg" in self.out_names) or bool(meta.get("aux_seg"))
        self.has_unified_lat = ("lat_mu" in self.out_names) and ("lat_b" in self.out_names)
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
        feed = {"img": x, "v": v_arr, "cmd": oh, "t_stop": ts_arr}
        outs = self.sess.run(None, {k: val for k, val in feed.items() if k in self.in_names})
        self.ms = (time.perf_counter() - t0) * 1000.0
        by_name = dict(zip(self.out_names, outs))
        mu = by_name.get("mu", outs[0])[0].astype(float)
        b = by_name.get("b", outs[1])[0].astype(float)
        aux_raw = None
        if "aux_seg" in by_name:
            aux_raw = by_name["aux_seg"][0]
        elif "seg" in by_name:
            aux_raw = by_name["seg"][0]
        else:
            for nm, arr in zip(self.out_names, outs):
                if nm not in ("mu", "b", "lat_mu", "lat_b") and getattr(arr, "ndim", 0) == 4:
                    aux_raw = arr[0]
                    break
        aux_seg = None
        if aux_raw is not None:
            aux_seg = np.asarray(aux_raw, dtype=np.float32)
            if self.seg_is_logits or float(aux_seg.min()) < -1e-3 or float(aux_seg.max()) > 1.0 + 1e-3:
                aux_seg = _sigmoid(aux_seg)
        lat = None
        if "lat_mu" in by_name and "lat_b" in by_name:
            lmu = by_name["lat_mu"][0].astype(float)
            lsd = np.sqrt(2.0) * by_name["lat_b"][0].astype(float)
            lat = dict(e=float(lmu[0]), psi=float(lmu[1]), W=float(lmu[2]),
                       sd_e=float(lsd[0]), sd_psi=float(lsd[1]), sd_W=float(lsd[2]))
        crop_top = 0.0 if self.seg_full_frame else float(self.spec.get("crop_top", 0.45))
        return dict(mu=mu, b=b, seg=aux_seg, aux_seg=aux_seg, crop_top=crop_top, lat=lat, ms=self.ms, cmd=c)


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
    # Exact rigid-body circle passing through camera (0, 0) and (x_c, y_c) tangent to bus heading at rear axle (-CAM_FWD, 0):
    # (CAM_FWD + x_c)^2 + (R - y_c)^2 = CAM_FWD^2 + R^2 => kappa = 1/R = y_c / (x_c*(CAM_FWD + 0.5*x_c) + 0.5*y_c^2)
    denom = x_c * (C.CAM_FWD + 0.5 * x_c) + 0.5 * y_c * y_c
    if denom <= 1e-3:
        return 0.0
    kappa = y_c / denom
    delta = math.atan(C.WHEELBASE * kappa)
    return float(np.clip(delta, -max_steer_r, max_steer_l))
