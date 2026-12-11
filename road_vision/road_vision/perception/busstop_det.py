"""Vision-only bus-stop shelter detector & range estimator (models/busstop_det.onnx).

Crops the forward right-curb region of the front RGB image and runs a compact MobileNetV3 ONNX model on CPU
to detect bus-stop shelters and estimate longitudinal route distance (m) for StopManager visual anchoring.
Pure camera-only inference: never touches CARLA GT or map state.
"""
import json
import os
import cv2
import numpy as np


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = os.path.join("models", "busstop_det.onnx")
DEFAULT_RIGHT_MODEL = os.path.join("models", "busstop_right_det.onnx")
CROP_Y0, CROP_Y1 = 60, 340
CROP_X0, CROP_X1 = 240, 640
IN_H, IN_W = 128, 192
MAX_DIST_M = 60.0
RIGHT_MIN_DIST_M = -4.0
RIGHT_MAX_DIST_M = 28.0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class BusStopONNX:
    """ONNX Runtime CPU bus-stop shelter detector matching the ShelterDetector duck-type interface."""

    name = "onnx_busstop"

    def __init__(self, model_path=None, conf_thr=0.80, min_dist=6.0, max_dist=22.0, threads=1):
        import onnxruntime as ort

        p = model_path or DEFAULT_MODEL
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"busstop_det model not found at {p}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.conf_thr = float(conf_thr)
        self.min_dist = float(min_dist)
        self.max_dist = float(max_dist)

        meta_p = os.path.splitext(p)[0] + ".json"
        crop = [CROP_Y0, CROP_Y1, CROP_X0, CROP_X1]
        in_hw = [IN_H, IN_W]
        max_d = MAX_DIST_M
        if os.path.isfile(meta_p):
            try:
                meta = json.load(open(meta_p, encoding="utf-8"))
                crop = meta.get("crop", crop)
                in_hw = meta.get("in_hw", in_hw)
                max_d = float(meta.get("max_dist_m", max_d))
            except Exception:
                pass
        self.crop = tuple(int(v) for v in crop)
        self.in_hw = tuple(int(v) for v in in_hw)
        self.max_dist_m = max_d

    def detect(self, bgr):
        if bgr is None:
            return None
        H, W = bgr.shape[:2]
        y0, y1, x0, x1 = self.crop
        sub = bgr[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        if sub.size == 0:
            return None
        in_h, in_w = self.in_hw
        rz = cv2.resize(sub, (in_w, in_h), interpolation=cv2.INTER_AREA)
        x = (rz[..., ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.sess.run(None, {self.in_name: x})[0][0]
        prob = float(_sigmoid(out[0]))
        dist = float(_sigmoid(out[1])) * self.max_dist_m
        if prob < self.conf_thr or not (self.min_dist <= dist <= self.max_dist):
            return None
        return dict(dist_m=round(dist, 2), conf=round(prob, 3), box=(x0, y0, x1 - x0, y1 - y0))


class BusStopRightONNX:
    """ONNX Runtime CPU right-curb camera native bus-stop shelter detector & close-range distance estimator.
    Uses the forward-right curb camera (480x270) to visually confirm bus shelters beside/just ahead of the bus."""

    name = "onnx_busstop_right"

    def __init__(self, model_path=None, conf_thr=0.72, min_dist=-1.5, max_dist=20.0, threads=1):
        import onnxruntime as ort

        p = model_path or DEFAULT_RIGHT_MODEL
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"busstop_right_det model not found at {p}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.conf_thr = float(conf_thr)
        self.min_dist = float(min_dist)
        self.max_dist = float(max_dist)

        meta_p = os.path.splitext(p)[0] + ".json"
        crop = [20, 260, 0, 480]
        in_hw = [128, 192]
        d_lo, d_hi = RIGHT_MIN_DIST_M, RIGHT_MAX_DIST_M
        if os.path.isfile(meta_p):
            try:
                meta = json.load(open(meta_p, encoding="utf-8"))
                crop = meta.get("crop", crop)
                in_hw = meta.get("in_hw", in_hw)
                d_lo = float(meta.get("min_dist_m", d_lo))
                d_hi = float(meta.get("max_dist_m", d_hi))
            except Exception:
                pass
        self.crop = tuple(int(v) for v in crop)
        self.in_hw = tuple(int(v) for v in in_hw)
        self.d_lo = d_lo
        self.d_hi = d_hi

    def detect(self, right_bgr):
        if right_bgr is None:
            return None
        H, W = right_bgr.shape[:2]
        y0, y1, x0, x1 = self.crop
        sub = right_bgr[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        if sub.size == 0:
            return None
        in_h, in_w = self.in_hw
        rz = cv2.resize(sub, (in_w, in_h), interpolation=cv2.INTER_AREA)
        x = (rz[..., ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.sess.run(None, {self.in_name: x})[0][0]
        prob = float(_sigmoid(out[0]))
        dist = self.d_lo + float(_sigmoid(out[1])) * (self.d_hi - self.d_lo)
        if prob < self.conf_thr or not (self.min_dist <= dist <= self.max_dist):
            return None
        return dict(dist_m=round(dist, 2), conf=round(prob, 3), box=(x0, y0, x1 - x0, y1 - y0), cam="right")
