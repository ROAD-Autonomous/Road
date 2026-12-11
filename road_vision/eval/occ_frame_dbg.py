"""R8-10: per-frame occluder trace. python eval/occ_frame_dbg.py SC NOISE SEED T0 T1 ['k=v']: raw occ blobs (box, Z, Y_in, par, res),
occ_d / occ_miss / occ_hist and brake src for frames with T0 <= t <= T1."""
import sys
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
import road_vision.control.planner as P
i, nz, sd, t0, t1 = int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
sc = ALL[i](nz); sc["opts"] = _kv(sys.argv[6] if len(sys.argv) > 6 else ""); sc["seed"] = sd
raw = {}
_d = P.detect_peds_occluders
def det(*a, **k):
    pd, oc = _d(*a, **k); raw['o'] = [dict(q) for q in oc]; return pd, oc
P.detect_peds_occluders = det
n = [0]
class TC(P.Controller):
    def step(self, img, v, *a, **kw):
        raw['o'] = []
        r = super().step(img, v, *a, **kw); n[0] += 1; t = n[0] * 0.05
        if t0 <= t <= t1:
            f = lambda x: None if x is None else round(float(x), 2)
            print(round(t, 2), round(v, 2), self.dbg["brake_src"], f(self.occ_d), self.occ_miss, sum(self.occ_hist),
                  [(q["box"], f(q["Z"]), f(q.get("Y_in")) if not isinstance(q.get("Y_in"), bool) else q.get("Y_in"), f(q.get("par")), f(q.get("res"))) for q in raw['o']])
        return r
E.run(sc, controller_cls=TC)
