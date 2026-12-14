"""R35 learned lateral head, runtime side (CARLA_OPTS lat_head="cnn", A/B, default "off"; CARLA 미검증).
Camera image only -> (e, psi, W) with a Laplace scale per output; used as one more measurement in perception/latfilter.py
with its own R (planner._lat_filter). No GT, no map: the model file is trained offline (train/lathead/, DGX Spark) on
carla_bridge/recorder.py dumps and exported to ONNX; this file runs it with onnxruntime on the CPU (laptop fallback).
Model file + sidecar spec: models/lathead.onnx + models/lathead.json (weights stay out of git, models/*.onnx ignored).
preprocess() is shared with the training loader, so train and runtime see the same pixels."""
import json, os, time
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL = os.path.join(ROOT, "models", "lathead.onnx")
ARCHS = ("tiny", "r18")


def model_for(arch="tiny"):
    """R36: default ONNX path per architecture: models/lathead_tiny.onnx / models/lathead_r18.onnx (+ .json spec)."""
    if arch not in ARCHS:
        raise ValueError(f"lat_head_arch {arch!r} not in {ARCHS}")
    return os.path.join(ROOT, "models", f"lathead_{arch}.onnx")
OUTPUTS = ("e", "psi", "W")                 # e: camera point lateral offset from the lane centre (m, LEFT +, = est_lat);
                                            # psi: bus heading vs the lane (rad, LEFT +); W: lane centre -> right road edge (m)
SPEC_DEFAULT = dict(input_hw=[72, 224], crop_top=0.45, mean=[0.45, 0.45, 0.45], std=[0.25, 0.25, 0.25])


def spec_path(model_path):
    return os.path.splitext(model_path)[0] + ".json"


_clahe_cache = {}


def preprocess(img_bgr, spec=SPEC_DEFAULT):
    """BGR uint8 HxWx3 (any size) -> float32 3xHxW: drop the top crop_top of the rows (sky / buildings), resize,
    optional CLAHE on L channel (only if spec.get('clahe') is True), RGB, normalise."""
    h = img_bgr.shape[0]
    y0 = int(round(h * float(spec["crop_top"])))
    H, W = spec["input_hw"]
    x = cv2.resize(img_bgr[y0:], (int(W), int(H)), interpolation=cv2.INTER_AREA)
    if spec.get("clahe"):
        clip = float(spec.get("clahe_clip", 2.0))
        grid = tuple(int(v) for v in spec.get("clahe_grid", (4, 8)))
        key = (clip, grid)
        cl = _clahe_cache.get(key)
        if cl is None:
            cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
            _clahe_cache[key] = cl
        lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cl.apply(lab[..., 0])
        x = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    x = x[:, :, ::-1].astype(np.float32) / 255.0
    x = (x - np.asarray(spec["mean"], np.float32)) / np.asarray(spec["std"], np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


class LatHead:
    """ONNX model: input 'img' N x 3 x H x W -> 'mu' N x 3 (e m, psi rad, W m) and 'b' N x 3 Laplace scale (same units).
    __call__ -> dict(e, psi, W, sd_e, sd_psi, sd_W) with sd = sqrt(2) b (Laplace standard deviation); .ms = last call."""

    def __init__(self, path=None, threads=1):
        import onnxruntime as ort
        path = path or DEFAULT_MODEL
        if not os.path.isabs(path) and not os.path.exists(path):
            cand = os.path.join(ROOT, path)
            if os.path.exists(cand):
                path = cand
        if not os.path.exists(path):
            raise FileNotFoundError(f"lat_head=cnn needs a trained model at {path} (+ {os.path.basename(spec_path(path))}); "
                                    "train/export it with train/lathead (docs/CARLA_RUN.md 3-25)")
        sp = spec_path(path)
        self.spec = dict(SPEC_DEFAULT, **(json.load(open(sp, encoding="utf-8")) if os.path.exists(sp) else {}))
        o = ort.SessionOptions(); o.intra_op_num_threads = int(threads); o.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.path, self.ms = path, None

    def __call__(self, img_bgr):
        t0 = time.perf_counter()
        x = preprocess(img_bgr, self.spec)[None]
        mu, b = self.sess.run(["mu", "b"], {self.inp: x})
        self.ms = (time.perf_counter() - t0) * 1000.0
        mu, sd = mu[0].astype(float), np.sqrt(2.0) * b[0].astype(float)
        return dict(e=mu[0], psi=mu[1], W=mu[2], sd_e=sd[0], sd_psi=sd[1], sd_W=sd[2])
