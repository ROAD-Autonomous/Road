"""R25b fs_source='yolop320': YOLOP-320 (hustvl, MIT) drivable-area mask as the freespace_guard corridor source.
Only the drivable head is used (the lane head failed, research/yolop/YOLOP_EVAL.md). Preprocessing as the official
test_onnx.py: letterbox to 320 (pad 114), RGB /255, ImageNet mean/std, argmax, crop the pad, nearest resize back.
Weights (31 MB, not in git): models/yolop-320-320.onnx or env ROAD_YOLOP_ONNX. AsyncMask runs it on a background
thread (the R25 UFLD pattern): started every EVERY-th frame when idle, a mask is valid VALID_S s after its image."""
import os
import threading
import numpy as np
import cv2

MEAN, STD, SIZE = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225]), 320


def default_path():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.environ.get("ROAD_YOLOP_ONNX", os.path.join(root, "models", "yolop-320-320.onnx"))


class YOLOP:
    def __init__(self, path=None, threads=2):
        import onnxruntime as ort
        o = ort.SessionOptions(); o.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path or default_path(), o, providers=["CPUExecutionProvider"])

    def both(self, img):
        """HYBRID distillation targets: BGR image -> (drivable, lane-line) bool masks (H, W), one forward pass."""
        h, w = img.shape[:2]
        r = SIZE / max(h, w)
        uw, uh = int(round(w * r)), int(round(h * r))
        dw, dh = (SIZE - uw) // 2, (SIZE - uh) // 2
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        canvas[dh:dh + uh, dw:dw + uw] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (uw, uh), interpolation=cv2.INTER_AREA)
        x = ((canvas.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        da, ll = self.sess.run(["drive_area_seg", "lane_line_seg"], {"images": np.ascontiguousarray(x)})
        out = []
        for o in (da, ll):
            m = np.argmax(o[0, :, dh:dh + uh, dw:dw + uw], axis=0).astype(np.uint8)
            out.append(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0)
        return out[0], out[1]

    def drivable(self, img):
        """BGR image -> bool mask (H, W), True = drivable."""
        h, w = img.shape[:2]
        r = SIZE / max(h, w)
        uw, uh = int(round(w * r)), int(round(h * r))
        dw, dh = (SIZE - uw) // 2, (SIZE - uh) // 2
        canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
        canvas[dh:dh + uh, dw:dw + uw] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (uw, uh), interpolation=cv2.INTER_AREA)
        x = ((canvas.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
        da = self.sess.run(["drive_area_seg"], {"images": np.ascontiguousarray(x)})[0]
        m = np.argmax(da[0, :, dh:dh + uh, dw:dw + uw], axis=0).astype(np.uint8)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0


class AsyncMask:
    EVERY, VALID_S = 3, 0.3

    def __init__(self, model):
        self.model, self.n, self._job, self._lock = model, 0, None, threading.Lock()
        self.mask, self.mask_t, self.ms = None, -1e9, []

    def _work(self, img, t):
        import time
        t0 = time.perf_counter()
        try:
            m = self.model.drivable(img)
        except Exception:
            m = None
        with self._lock:
            self.ms.append((time.perf_counter() - t0) * 1e3)
            if m is not None:
                self.mask, self.mask_t = m, t

    def wait(self):
        if self._job is not None:
            self._job.join()

    def step_peek(self, t):
        """The latest mask if fresh, without starting a job (a second user in the same frame)."""
        with self._lock:
            m, mt = self.mask, self.mask_t
        return m if m is not None and t - mt <= self.VALID_S + 1e-9 else None

    def step(self, img, t):
        """Maybe start a job on this frame; -> the latest mask if it is at most VALID_S old, else None (stale)."""
        if self.n % self.EVERY == 0 and not (self._job is not None and self._job.is_alive()):
            self._job = threading.Thread(target=self._work, args=(img.copy(), t), daemon=True)
            self._job.start()
        self.n += 1
        with self._lock:
            m, mt = self.mask, self.mask_t
        return m if m is not None and t - mt <= self.VALID_S + 1e-9 else None
