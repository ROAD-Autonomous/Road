"""R9: OpenCV/numpy compatibility smoke for the laptop venv. Runs every cv2 call the pipeline uses (grep of road_vision/,
sim/, carla_bridge/, eval/carla_*.py) on realistic arrays, then a short closed-loop pipeline (sim renderer -> Controller,
lane_keep and s3 noise ON, 120 frames each) and prints a hash of the controller outputs so two venvs can be compared.
Usage: python -m eval.cv_smoke   (exit 0 = all ops ran; prints versions, per-op OK/FAIL, pipeline hash)"""
import hashlib, os, sys, traceback
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

def ops():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    src = np.float32([[200, 250], [440, 250], [620, 359], [20, 359]]); dst = np.float32([[0, 0], [200, 0], [200, 400], [0, 400]])
    M = cv2.getPerspectiveTransform(src, dst)
    mask = (g > 128).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)) if hasattr(cv2, "getStructuringElement") else np.ones((5, 5), np.uint8)
    kf = cv2.KalmanFilter(4, 2); kf.transitionMatrix = np.eye(4, dtype=np.float32); kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
    canvas = np.zeros((360, 640, 3), np.uint8)
    tmp = os.path.join(ROOT, "reports", "_cv_smoke.png")
    return {
        "cvtColor BGR2GRAY/HSV/HLS": lambda: (cv2.cvtColor(img, cv2.COLOR_BGR2HSV), cv2.cvtColor(img, cv2.COLOR_BGR2HLS), g),
        "GaussianBlur": lambda: cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32),
        "blur": lambda: cv2.blur(g.astype(np.float32), (3, 3)),
        "Canny": lambda: cv2.Canny(g, 50, 150),
        "Sobel": lambda: cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3),
        "threshold": lambda: cv2.threshold(g, 128, 255, cv2.THRESH_BINARY)[1],
        "inRange": lambda: cv2.inRange(cv2.cvtColor(img, cv2.COLOR_BGR2HSV), np.array([100, 80, 50]), np.array([130, 255, 255])),
        "morphologyEx open/close": lambda: (cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)),
        "dilate": lambda: cv2.dilate(mask, k, iterations=1),
        "findContours": lambda: cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        "boundingRect": lambda: cv2.boundingRect(np.array([[1, 2], [30, 40], [5, 60]], np.int32)),
        "connectedComponentsWithStats": lambda: cv2.connectedComponentsWithStats(mask, connectivity=8)[0],
        "resize": lambda: cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA),
        "absdiff": lambda: cv2.absdiff(img, img[::-1].copy()),
        "getPerspectiveTransform + warpPerspective": lambda: cv2.warpPerspective(img, M, (200, 400), flags=cv2.INTER_LINEAR),
        "perspectiveTransform": lambda: cv2.perspectiveTransform(np.float32([[[300, 300]]]), M),
        "getAffineTransform": lambda: cv2.getAffineTransform(src[:3], dst[:3]),
        "fillPoly": lambda: cv2.fillPoly(canvas.copy(), [src.astype(np.int32)], (255, 255, 255)),
        "line": lambda: cv2.line(canvas.copy(), (0, 0), (100, 100), (0, 255, 0), 2),
        "KalmanFilter predict/correct": lambda: (kf.predict(), kf.correct(np.float32([[1], [2]]))),
        "dnn.NMSBoxes": lambda: cv2.dnn.NMSBoxes([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 5, 5]], [0.9, 0.8, 0.7], 0.25, 0.5),
        "imwrite/imread": lambda: (cv2.imwrite(tmp, img), cv2.imread(tmp), os.remove(tmp)),
    }

def pipeline(n=120):
    from sim import scenarios as S
    from eval import evaluator as E
    from road_vision.control.planner import Controller
    h = hashlib.sha256()
    class Done(Exception): pass
    for name in ("lane_keep", "s3_occluded"):
        sc = getattr(S, name)(True); st = dict(k=0)
        class Ctl(Controller):
            def step(self, img, v, *a, **kw):
                out = super().step(img, v, *a, **kw)
                h.update(np.round(np.asarray(out, float), 9).tobytes()); st["k"] += 1
                if st["k"] >= n:
                    raise Done()
                return out
        try:
            E.run(sc, controller_cls=Ctl)
        except Done:
            pass
    return h.hexdigest()[:16]

def main():
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, cv2 {cv2.__version__}")
    fail = 0
    for name, f in ops().items():
        try:
            f(); print(f"[OK]   {name}")
        except Exception as e:
            fail += 1; print(f"[FAIL] {name}: {type(e).__name__}: {e}")
    try:
        print(f"[OK]   pipeline (lane_keep + s3 ON, 120 frames each) hash {pipeline()}")
    except Exception:
        fail += 1; print("[FAIL] pipeline"); traceback.print_exc()
    print(f"=== cv_smoke: FAIL {fail}")
    sys.exit(1 if fail else 0)

if __name__ == "__main__":
    main()
