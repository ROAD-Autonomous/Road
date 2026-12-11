"""R8-22: per-frame pedestrian trace. python eval/ped_trace.py SC NOISE SEED T0 T1 ['k=v']
t v accel src occ_d | GT ped (Zt, Yt, walking) | raw ped dets (Z,Y) | tracks (id conf Z Y dY) | ped_info hits (id hit t_enter)"""
import sys
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import sim.world as W
import eval.evaluator as E
from eval.sweep import _kv
import road_vision.control.planner as P
i, nz, sd, t0, t1 = int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
sc = ALL[i](nz); sc["opts"] = _kv(sys.argv[6] if len(sys.argv) > 6 else ""); sc["seed"] = sd
st = {}
_r = W.Renderer.render
def render(self, bus, s_cam, t):
    st["s"], st["peds"], st["bus"] = s_cam, self.peds, bus
    return _r(self, bus, s_cam, t)
W.Renderer.render = render
f = lambda x: round(float(x), 2)
class TC(P.Controller):
    def step(self, img, v, *a, **kw):
        r = super().step(img, v, *a, **kw)
        t = self.t_run
        if t0 <= t <= t1:
            d = self.dbg
            gt = [(f(p.s - st["s"]), f(p.d - W.EGO_D), p.walking) for p in st["peds"]]
            raw = [(f(q["Z"]), f(q["Y"])) for q in self.pdets_raw]
            tr = [(id(q) % 1000, q.confirmed, f(q.Z), f(q.Y), f(q.dY)) for q in self.peds.tracks]
            pi = [(id(q) % 1000, h, f(te) if te != float("inf") else None) for q, h, te, ta in d.get("ped_info", [])]
            print(f(t), f(v), d.get("brake_src"), None if self.occ_d is None else f(self.occ_d), gt, raw, tr, pi)
        return r
E.run(sc, controller_cls=TC)
