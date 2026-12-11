"""R7-2: audit every vehicle detection (box, h*Z/f, w*Z/f, clipped) against GT (scoring only).
python -m eval.det_audit OUT.json SC_IDX NOISE SEED ['k=v,..']"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from sim import world
from sim.world import EGO_D
import eval.evaluator as E
from eval.sweep import _kv
import road_vision.control.planner as P
from road_vision import config as C

S = {}
_r = world.Renderer.render
def _render(self, bus, s_front, t):
    S["s_front"], S["t"] = s_front, t
    return _r(self, bus, s_front, t)
E.Renderer.render = _render
out, i, noise, seed = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])), int(sys.argv[4])
sc = ALL[i](noise); sc["opts"] = _kv(sys.argv[5] if len(sys.argv) > 5 else ""); sc["seed"] = seed
cars = sc["cars"]
recs = []
_dv = P.detect_vehicles
def dv(img, center, y_h, fs=None, **kw):
    ds = _dv(img, center, y_h, fs, **kw)
    sf = S["s_front"]
    for d in ds:
        x, y, w, h = d["box"]; Z = d["Z_ground"]
        gt = [c.s - sf for c in cars if abs(c.d - EGO_D) < 1.0 and 0 < c.s - sf < 70]
        recs.append(dict(t=round(S["t"], 2), Z=Z and round(Z, 2), clipped=bool(d["clipped"]), w=w, h=h, yb=y + h,
                         Wm=Z and round(w * Z / C.F, 2), Hm=Z and round(h * Z / C.F, 2), mc_up=bool(d["mc_up"]),
                         gt_lead=round(min(gt), 2) if gt else None,
                         true=bool(gt) and (Z is None or abs(min(gt) - Z) < max(3.0, 0.3 * Z))))
    return ds
P.detect_vehicles = dv
r = E.run(sc)
json.dump(dict(sc=sc["name"], noise=noise, seed=seed, unb=r["unnecessary_brakes"], by=r["unnecessary_by_src"], dets=recs), open(out, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
print(sc["name"], noise, seed, r["unnecessary_brakes"], r["unnecessary_by_src"], len(recs))
