import sys, os, json
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller
from road_vision import config as C
i, noise, seed = int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3])
sc = ALL[i](noise); sc["opts"] = _kv(""); sc["seed"] = seed
log = []
class TC(Controller):
    def _ped_conflict(self, t, v):
        r = super()._ped_conflict(t, v)
        if r[0] and abs(t.Y) >= C.CORRIDOR_HALF:
            log.append((len(log), round(t.Z,1), round(t.Y,2), round(t.dY,2), round(r[1],2), round(r[2],2), getattr(t,'appr_n',0), round(v,2), id(t)%10000))
        return r
r = E.run(sc, controller_cls=TC)
print(ALL[i].__name__, noise, seed, r['unnecessary_brakes'], r['ped_min_dist_m'], len(log))
for x in log[:12]: print(x)
