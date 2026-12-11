"""R8-26 cheap check: object speed of occluder blobs from the bottom-edge range over ~0.3 s (7 frames, least squares)
plus ego odometry, range from the pitch_kf horizon (and the fixed one for comparison). No behaviour change.
python -m eval.fastv_dbg OUT.json  -> per run, per GT car: first decision time, frames judged moving / parked."""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
import sim.world as W
import eval.evaluator as E
import road_vision.control.planner as P
from road_vision import config as C
N, V_MOV = 7, 3.0

def job(a):
    i, noise, seed = a
    sc = ALL[i](noise)
    if seed is not None:
        sc["seed"] = seed
    st = {}
    _r = W.Renderer.render
    def render(self, bus, s_cam, t):
        st["s"], st["cars"] = s_cam, self.cars
        return _r(self, bus, s_cam, t)
    W.Renderer.render = render
    _d = P.detect_peds_occluders
    def det(*a, **k):
        pd, oc = _d(*a, **k); st["occ"] = [dict(q) for q in oc]; return pd, oc
    P.detect_peds_occluders = det
    tracks, out = [], []
    class TC(P.Controller):
        def step(self, img, v, *a, **kw):
            st["occ"] = []
            r = super().step(img, v, *a, **kw)
            t = self.t_run
            yk = C.CY - C.F * math.tan(self.pitch_est or 0.0)
            for q in st["occ"]:
                if q["Z"] is None:
                    continue
                x, y, w, h = q["box"]; yb = y + h; cx = x + w / 2
                if yb - yk <= 0.5:
                    continue
                zk, zf = C.F * C.CAM_H / (yb - yk), q["Z"]
                best = None
                for tr in tracks:
                    if t - tr["h"][-1][0] < 0.2 and abs(cx - tr["cx"]) < max(15, w / 2) and abs(zf - tr["h"][-1][2]) < 0.3 * zf:
                        best = tr; break
                if best is None:
                    best = dict(h=[], cx=cx, t0=t); tracks.append(best)
                best["cx"] = cx; best["h"].append((t, zk, zf, v))
                hh = [e for e in best["h"] if t - e[0] <= 0.31]
                gt = None
                for c in st["cars"]:
                    zt = c.s - st["s"]
                    if zt > 0 and abs(zt - zf) < max(4.0, 0.3 * zt):
                        gt = ("parked" if c.parked else "moving", round(zt, 1), c.v)
                if len(hh) >= N:
                    ts = np.array([e[0] for e in hh]); vv = np.mean([e[3] for e in hh])
                    vk = vv + np.polyfit(ts, [e[1] for e in hh], 1)[0]
                    vf = vv + np.polyfit(ts, [e[2] for e in hh], 1)[0]
                else:
                    vk = vf = None
                out.append(dict(t=round(t, 2), tid=id(best) % 10000, age=round(t - best["t0"], 2), Z=round(zf, 1), gt=gt,
                                vk=None if vk is None else round(float(vk), 2), vf=None if vf is None else round(float(vf), 2)))
            return r
    E.run(sc, controller_cls=TC)
    res = dict(sc=sc["name"], noise=noise, seed=seed)
    for lab in ("parked", "moving"):
        rows = [o for o in out if o["gt"] and o["gt"][0] == lab]
        dec = [o for o in rows if o["vk"] is not None]
        res[lab] = dict(n=len(rows), first_det_t=rows[0]["t"] if rows else None,
                        first_dec_t=dec[0]["t"] if dec else None,
                        first_moving_t=next((o["t"] for o in dec if o["vk"] > V_MOV), None),
                        n_dec=len(dec), n_mov_kf=sum(o["vk"] > V_MOV for o in dec), n_mov_fix=sum(o["vf"] > V_MOV for o in dec),
                        vk_med=round(float(np.median([o["vk"] for o in dec])), 2) if dec else None,
                        vk_p5_p95=[round(float(np.percentile([o["vk"] for o in dec], p)), 2) for p in (5, 95)] if dec else None,
                        vf_p5_p95=[round(float(np.percentile([o["vf"] for o in dec], p)), 2) for p in (5, 95)] if dec else None)
    return res

if __name__ == "__main__":
    jobs = [(i, nz, s) for i, nz in ((11, True), (12, True), (6, True), (6, False)) for s in (None, 500, 501, 502, 503)]
    with Pool(int(os.environ.get("POOL", "8"))) as p:
        res = p.map(job, jobs)
    for r in res:
        print(json.dumps(r))
    json.dump(res, open(sys.argv[1], "w"), indent=1)
