"""R8-30 measurement: separability (ROC AUC) of two parked-vs-moving cues on synthetic traces (합성 시뮬, CARLA 미검증).
Positive = moving adjacent car (s9_cut_in, s9n_side_pass); negative = parked occluders (s3 van, s6/s6n in-lane parked car).
5 seeds (base, 500-503) x noise OFF/ON. Boxes are GT projections (oracle localisation: this measures the cue, not the
detector). Feature at T s after first sight (box >= 8 px tall, Z <= 45 m, inside the image), frames in (0, T]: see feature().
Defaults are not changed and nothing is wired into braking. Writes reports/r8/r830/parked_cues.json and prints the table."""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from road_vision import config as C
from road_vision.perception import motion_cues as M
from sim import scenarios as S
from sim import world as W
from eval import evaluator as E

SCEN = dict(s9_cut_in=True, s9n_side_pass=True, s3_occluded=False, s6_stop_blocked=False, s6n_box_shadow=False)
SEEDS = [None, 500, 501, 502, 503]
WINDOWS = (0.25, 0.5, 1.0)

class Done(Exception):
    pass

def gt_box(rend, cam, car):
    hw = car.Wd / 2
    pts = []
    for d in (car.d - hw - 0.1, car.d + hw + 0.1):
        x, y, _ = rend.road.pose(car.s - 0.3, d); pts.append((x, y, 0.0))
    for d in (car.d - hw, car.d + hw):
        x, y, _ = rend.road.pose(car.s, d); pts.append((x, y, car.Hh))
    p = rend._proj(cam, pts)
    if len(p) < 4:
        return None
    p = np.array(p)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())

def job(args):
    name, seed, noise = args
    sc = getattr(S, name)(noise)
    if seed is not None:
        sc["seed"] = seed
    st = dict(prev=None, first={}, rows={})
    orig = W.Renderer.render
    def render(self, bus, s_front, t):
        img = orig(self, bus, s_front, t)
        cam = bus.camera()
        cur = {}
        for i, car in enumerate(self.cars):
            b = gt_box(self, cam, car)
            if b is None:
                continue
            Z = car.s - s_front
            if b[3] - b[1] >= 8 and 0 < Z <= 45 and b[0] >= 0 and b[2] < C.IMG_W and b[3] < C.IMG_H - 1:
                cur[i] = b
                st["first"].setdefault(i, t)
        if st["prev"] is not None:
            pimg, pboxes = st["prev"]
            for i, b in cur.items():
                if i in pboxes and t - st["first"][i] <= max(WINDOWS) + 1e-6:
                    vb, det = M.contact_band_motion(pimg, img, pboxes[i], b, bus.v)
                    vn = det["v_noref"] if vb is not None else None
                    wa = M.wheel_texture_change(pimg, img, pboxes[i], b)
                    st["rows"].setdefault(i, []).append((round(t - st["first"][i], 3), vb, wa,
                                                        float(self.cars[i].v), bool(self.cars[i].parked), vn))
        st["prev"] = (img, cur)
        if st["first"] and all(t - f > max(WINDOWS) + 0.06 for f in st["first"].values()) and len(st["first"]) == len(self.cars):
            raise Done()
        return img
    W.Renderer.render = render
    try:
        E.run(sc)
    except Done:
        pass
    finally:
        W.Renderer.render = orig
    return dict(scenario=name, seed=sc["seed"], noise=noise, moving=SCEN[name], cars={str(k): v for k, v in st["rows"].items()})

def auc(pos, neg):
    pos, neg = [p for p in pos if p is not None], [n for n in neg if n is not None]
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))

def feature(rows, T, k):
    """band (k=1): |mean signed per-frame speed| = |integrated own displacement| / time (per-frame noise averages out);
    wheel (k=2): median normalised texture change."""
    v = [r[k] for r in rows if r[0] <= T and r[k] is not None]
    if not v:
        return None, 0
    return (abs(float(np.mean(v))) if k in (1, 5) else float(np.median(v))), len(v)

def main():
    jobs = [(n, s, z) for n in SCEN for s in SEEDS for z in (False, True)]
    with Pool(int(os.environ.get("POOL", "8"))) as p:
        res = p.map(job, jobs)
    out = os.path.join(ROOT, "reports", "r8", "r830"); os.makedirs(out, exist_ok=True)
    table = []
    for noise in (False, True, None):
        for T in WINDOWS:
            row = dict(noise={False: "OFF", True: "ON", None: "ALL"}[noise], T=T)
            for k, cue in ((1, "band"), (5, "band_noref"), (2, "wheel")):
                pos, neg, npos, nneg = [], [], 0, 0
                for r in res:
                    if noise is not None and r["noise"] != noise:
                        continue
                    for rows in r["cars"].values():
                        mv = not rows[0][4]
                        f, n = feature(rows, T, k)
                        (pos if mv else neg).append(f)
                row[cue] = auc(pos, neg)
                row[cue + "_n"] = f"{sum(x is not None for x in pos)}/{len(pos)} vs {sum(x is not None for x in neg)}/{len(neg)}"
                row[cue + "_med"] = (None if not [x for x in pos if x is not None] else round(float(np.median([x for x in pos if x is not None])), 3),
                                     None if not [x for x in neg if x is not None] else round(float(np.median([x for x in neg if x is not None])), 3))
            table.append(row)
    json.dump(dict(runs=res, table=table), open(os.path.join(out, "parked_cues.json"), "w"), indent=0)
    for r in table:
        print(r)

if __name__ == "__main__":
    main()
