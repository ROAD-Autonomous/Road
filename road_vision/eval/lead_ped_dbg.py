import sys
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller
sc = ALL[4](True); sc["opts"] = _kv("lead_ped_supp=1"); sc["seed"] = 500
n=[0]
class TC(Controller):
    def step(self, img, v, *a, **kw):
        r = super().step(img, v, *a, **kw); n[0]+=1
        if 285 <= n[0] <= 305:
            print(n[0], round(v,2), self.dbg["brake_src"], [(round(t.Z,1), round(t.W_m,2), t.box, t.confirmed, getattr(t,'ped_like',None), int(getattr(t,'blind',0))) for t in self.tracker.tracks],
                  [(round(p.Z,1), round(p.Y,2), p.box, p.misses, p.confirmed) for p in self.peds.tracks if p.Z < 15])
        return r
E.run(sc, controller_cls=TC)
