"""HYBRID2 light_cls (OPTS light_cls, default OFF): lamp state of a YOLO traffic-light box from a tiny crop CNN
(train/light_cls) instead of the HSV hue count. UNTRAINED in the repo: there are no CARLA light-state labels yet (they
come from --rec_actors recordings). With light_cls on and no weights file the call raises, so nothing silently falls
back. CARLA 미검증.
Input: the box grown by PAD on every side, resized to IN_H x IN_W (portrait), RGB / 255, NCHW float32.
Output classes CLASSES; color() maps red / yellow / green to the HSV detector's colour strings and off -> None."""
import json, os
import cv2
import numpy as np
from .. import config as C

CLASSES = ("red", "yellow", "green", "off")
IN_H, IN_W, PAD = 32, 16, 0.15
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_sess = {}


def crop(img, box, pad=PAD):
    x, y, w, h = (float(v) for v in box)
    x0, y0 = int(round(x - pad * w)), int(round(y - pad * h))
    x1, y1 = int(round(x + w + pad * w)), int(round(y + h + pad * h))
    H, W = img.shape[:2]
    c = img[max(y0, 0): min(y1, H), max(x0, 0): min(x1, W)]
    if c.size == 0:
        return None
    return cv2.resize(c, (IN_W, IN_H), interpolation=cv2.INTER_AREA)


def to_input(crops_bgr):
    a = np.stack([c[..., ::-1] for c in crops_bgr]).astype(np.float32) / 255.0
    return a.transpose(0, 3, 1, 2).copy()


def session(path=None):
    p = path or C.OPTS.get("light_cls_model", "models/light_cls.onnx")
    p = p if os.path.isabs(p) else os.path.join(ROOT, p)
    if p not in _sess:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"light_cls on but no weights at {p} (untrained: run train/light_cls/train.py first)")
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])
        meta = {}
        js = os.path.splitext(p)[0] + ".json"
        if os.path.isfile(js):
            meta = json.load(open(js, encoding="utf-8"))
        _sess[p] = (s, s.get_inputs()[0].name, tuple(meta.get("classes", CLASSES)))
    return _sess[p]


def predict(img, boxes, path=None):
    """-> [(class name, prob)] per box ((None, 0.0) for an empty crop)."""
    cs = [crop(img, b) for b in boxes]
    ok = [i for i, c in enumerate(cs) if c is not None]
    out = [(None, 0.0)] * len(boxes)
    if not ok:
        return out
    s, name, classes = session(path)
    lg = s.run(None, {name: to_input([cs[i] for i in ok])})[0]
    e = np.exp(lg - lg.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
    for j, i in enumerate(ok):
        k = int(p[j].argmax()); out[i] = (classes[k], float(p[j, k]))
    return out


def color(img, box, path=None):
    """(colour string or None, prob) in the HSV detector's vocabulary."""
    c, p = predict(img, [box], path)[0]
    return (c if c in ("red", "yellow", "green") else None), p
