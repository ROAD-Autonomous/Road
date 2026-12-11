import sys
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller
sc = ALL[5](True); sc["opts"] = _kv(sys.argv[1]); sc["seed"] = 501
out=[]
class TC(Controller):
    def step(self, img, v, *a, **kw):
        r = super().step(img, v, *a, **kw)
        tr = round(getattr(self, "t_run", len(out)*0.05), 2)
        out.append((tr, round(v,2), self.dbg["brake_src"]))
        return r
r=E.run(sc, controller_cls=TC)
first=[x for x in out if x[0]>=12.0 and x[2]=='ped'][:1]
print(sys.argv[1] or 'off', [x for x in out if x[0] in (11.3,12.0,12.5,12.6)], 'first ped brake after 12 s', first, r['ped_min_dist_m'])
