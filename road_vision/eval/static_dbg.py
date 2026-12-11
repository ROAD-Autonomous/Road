import sys
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller
from road_vision import config as C
i, nz, sd = int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3])
sc = ALL[i](nz); sc["opts"] = _kv("ped_static=1"); sc["seed"] = sd
class TC(Controller):
    def _ped_conflict(self, t, v):
        r = super()._ped_conflict(t, v)
        if abs(t.Y) >= C.CORRIDOR_HALF and t.Y * t.dY < 0 and abs(t.dY) > 0.3:
            st = getattr(t, 'st', None)
            print(round(self.t_run,2), round(t.Z,1), round(t.Y,2), round(t.dY,2), r[0], None if st is None else (round(st[0]/st[1],2), st[2]), t.misses, id(t)%10000)
        return r
E.run(sc, controller_cls=TC)
