"""R8-16: per-frame occluder blobs with appearance scores. python eval/occ_vs_dbg.py SC NOISE SEED T0 T1
Prints t v src occ_d and per raw occluder blob: box, Z, vs_min (both side edges), vs_max (one side edge)."""
import sys
import numpy as np, cv2
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
import road_vision.control.planner as P
from road_vision.perception.upright import VS_T
i, nz, sd, t0, t1 = int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
sc = ALL[i](nz); sc["opts"] = _kv(sys.argv[6] if len(sys.argv) > 6 else ""); sc["seed"] = sd
raw = {}
_d = P.detect_peds_occluders
def det(*a, **k):
    pd, oc = _d(*a, **k); raw['o'] = [dict(q) for q in oc]; return pd, oc
P.detect_peds_occluders = det
def vs2(img, box):
    x, y, w, h = (int(v) for v in box); b = img[max(y, 0): y + h, max(x, 0): x + w]
    if b.shape[0] < 5 or b.shape[1] < 5: return None, None
    g = cv2.blur(b.max(axis=2).astype(np.float32), (1, 3))
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[1:-1] / 4.0
    s = np.maximum((gx > VS_T).mean(axis=0), (gx < -VS_T).mean(axis=0)); m = s.shape[0] // 2
    return round(float(min(s[:m].max(), s[m:].max())), 2), round(float(s.max()), 2)
n = [0]
class TC(P.Controller):
    def step(self, img, v, *a, **kw):
        raw['o'] = []
        r = super().step(img, v, *a, **kw); n[0] += 1; t = n[0] * 0.05
        if t0 <= t <= t1 and raw['o']:
            print(round(t, 2), round(v, 2), self.dbg["brake_src"], None if self.occ_d is None else round(self.occ_d, 1),
                  [(q["box"], None if q["Z"] is None else round(q["Z"], 1)) + vs2(img, q["box"]) for q in raw['o']])
        return r
E.run(sc, controller_cls=TC)
