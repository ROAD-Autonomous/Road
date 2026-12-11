"""R8-22: pedestrian candidate blobs and the mc upright test per frame. python eval/ped_cand_dbg.py SC NOISE SEED T0 T1 ['k=v']"""
import sys
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
import road_vision.control.planner as P
import road_vision.perception.objects as O
from road_vision.perception.upright import expected_parallax, residual_score
from road_vision import config as C
i, nz, sd, t0, t1 = int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
sc = ALL[i](nz); sc["opts"] = _kv(sys.argv[6] if len(sys.argv) > 6 else ""); sc["seed"] = sd
T = [0.0]; log = []
_b, _u = O._blobs, O._upright_ok
def blobs(mask, min_area, open_=True, labels=False):
    r = _b(mask, min_area, open_, labels)
    if labels and t0 <= T[0] <= t1:
        log.append(("blobs", [tuple(int(v) for v in s) for s in r[0]]))
    return r
def up(fs, box, thr, Z):
    ok = _u(fs, box, thr, Z)
    if thr == O.RES_PED and t0 <= T[0] <= t1:
        par = expected_parallax(fs["ds"], Z, box[3] * Z / C.F) if fs.get("res") is not None and Z else None
        rs = residual_score(fs["res"], box) if fs.get("res") is not None else None
        log.append(("ped_up", tuple(int(v) for v in box), round(Z, 2), None if par is None else round(par, 2), None if rs is None else round(rs, 3), ok))
    return ok
O._blobs, O._upright_ok = blobs, up
P.detect_peds_occluders.__globals__["_blobs"] = blobs
P.detect_peds_occluders.__globals__["_upright_ok"] = up
class TC(P.Controller):
    def step(self, img, v, *a, **kw):
        T[0] = getattr(self, "t_run", 0.0) + 0.05
        log.clear()
        r = super().step(img, v, *a, **kw)
        if t0 <= self.t_run <= t1:
            print(round(self.t_run, 2), round(v, 2), log)
        return r
E.run(sc, controller_cls=TC)
