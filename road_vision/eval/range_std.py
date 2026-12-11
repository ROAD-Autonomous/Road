"""R8-17 (b): std of the measured ground-row range error (Z_meas - Z_true) for the s3 van (largest occluder blob) and a lead
car (largest vehicle detection), fixed y_h = CY vs y_h from the pitch Kalman estimate (same run; behaviour unchanged).
python -m eval.range_std OUT.json"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
import sim.world as W
import eval.evaluator as E
import road_vision.control.planner as P
from road_vision import config as C

def job(a):
    i, seed = a
    sc = ALL[i](True)
    if seed is not None:
        sc["seed"] = seed
    st, rows = {}, []
    _r = W.Renderer.render
    def render(self, bus, s_cam, t):
        st["s"], st["cars"], st["th"] = s_cam, self.cars, self.pitch
        return _r(self, bus, s_cam, t)
    W.Renderer.render = render
    _dv, _do = P.detect_vehicles, P.detect_peds_occluders
    def dv(*a, **k):
        d = _dv(*a, **k); st["veh"] = [x["box"] for x in d if not x.get("clipped")]; return d
    def do(*a, **k):
        pd, oc = _do(*a, **k); st["occ"] = [q["box"] for q in oc]; return pd, oc
    P.detect_vehicles, P.detect_peds_occluders = dv, do
    class TC(P.Controller):
        def step(self, img, v, *a, **kw):
            st["veh"], st["occ"] = [], []
            r = super().step(img, v, *a, **kw)
            boxes = st["occ"] if i == 6 else st["veh"]
            if boxes and self.pitch_est is not None:
                x, y, w, h = max(boxes, key=lambda b: b[2])
                yb = y + h
                ahead = [c for c in st["cars"] if c.s > st["s"]]
                if ahead:
                    zt = min(c.s for c in ahead) - st["s"]
                    yk = C.CY - C.F * math.tan(self.pitch_est); yo = C.CY - C.F * math.tan(st["th"])
                    rows.append((zt, C.F * C.CAM_H / (yb - C.CY), C.F * C.CAM_H / (yb - yk), C.F * C.CAM_H / (yb - yo)))
            return r
    E.run(sc, controller_cls=TC)
    a_ = np.array(rows) if rows else np.zeros((0, 4))
    m = (a_[:, 0] >= 8) & (a_[:, 0] <= 30) if len(a_) else np.zeros(0, bool)
    e = a_[m][:, 1:] - a_[m][:, :1]
    rel = e / a_[m][:, :1]
    f = lambda x: round(float(x), 3)
    return dict(sc=sc["name"], seed=seed, n=int(m.sum()), std_fixed=f(e[:, 0].std()), std_kf=f(e[:, 1].std()), std_oracle=f(e[:, 2].std()),
                relstd_fixed=f(rel[:, 0].std()), relstd_kf=f(rel[:, 1].std()), relstd_oracle=f(rel[:, 2].std()),
                bias_fixed=f(e[:, 0].mean()), bias_kf=f(e[:, 1].mean())) if m.sum() > 5 else dict(sc=sc["name"], seed=seed, n=int(m.sum()))

if __name__ == "__main__":
    jobs = [(i, s) for i in (6, 3, 2) for s in (None, 500, 501, 502, 503)]
    with Pool(int(os.environ.get("POOL", "8"))) as p:
        res = p.map(job, jobs)
    for r in res:
        print(json.dumps(r))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
