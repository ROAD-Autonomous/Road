"""R8-6c: per-frame lead / vertical-structure trace.  python -m eval.vs_trace OUT.json SC_IDX NOISE SEED ['k=v,..']
Records per frame: brake src, accel, lead Z, stop_d, alt, and every confirmed vehicle track's Z, Vs median, flat/upright latch."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller
from road_vision.perception.upright import residual_score, expected_parallax
from road_vision import config as C

def main():
    out, i, noise, seed = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])), int(sys.argv[4])
    sc = ALL[i](noise); sc["opts"] = _kv(sys.argv[5] if len(sys.argv) > 5 else ""); sc["seed"] = seed
    rows = []
    class TC(Controller):
        def step(self, img, v, side=None, **kw):
            r = super().step(img, v, side=side) if side is not None else super().step(img, v)
            d = self.dbg; ld = d["lead"]
            rows.append(dict(n=len(rows), v=round(float(v), 3), src=d["brake_src"], a_acc=None if d["a_acc"] is None else round(d["a_acc"], 2),
                             lead=None if ld is None else (round(ld.Z, 2), id(ld) % 10000), stop_d=None if self.stop_d is None else round(self.stop_d, 2),
                             alt=self.alt, state=self.state,
                             tr=[(id(t) % 10000, round(t.Z, 1), round(float(np.median(t.Vs)), 2) if getattr(t, "Vs", None) else None,
                                  int(getattr(t, "vs_flat", False)), int(getattr(t, "upright", False)), getattr(t, "vs_flat_n", 0), list(t.box), t.hits,
                                  None if d.get('res') is None else round(residual_score(d['res'], t.box), 3),
                                  round(expected_parallax(self.gm.ds, max(t.Z, 1.0), t.box[3] * t.Z / C.F), 3))
                                 for t in self.tracker.tracks if t.confirmed]))
            return r
    r = E.run(sc, controller_cls=TC)
    res = dict(stop_err=r.get("stop_err_m"), unb=r["unnecessary_brakes"], rows=rows)
    json.dump(res, open(out, "w"), default=str)
    print(out, r.get("stop_err_m"), r["unnecessary_brakes"])

if __name__ == "__main__":
    main()
