"""R8-31 measurement: contact-band cue (ego motion removed) with the camera pitch removed from the band row before
differencing. Variants: none (= R8-30 v_noref), pitch_kf (controller's R8-17 oscillator-Kalman estimate, dbg pitch_est,
computed with the default mc path; pitch_kf itself stays OFF so control is unchanged), oracle (true sim pitch = ceiling).
Same 40 runs / windows as eval/parked_cues.py. 합성 시뮬, CARLA 미검증. Writes reports/r8/r831/parked_cues_pitch.json."""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from road_vision import config as C
from road_vision.control.planner import Controller
from road_vision.perception import motion_cues as M
from sim import scenarios as S
from sim import world as W
from eval import evaluator as E
from eval.parked_cues import SCEN, SEEDS, WINDOWS, Done, gt_box, auc

VARIANTS = ("none", "pitch_kf", "oracle")

from eval.pitch_init import VPInitKF, INIT_K
PREROLL_N = int(os.environ.get("PREROLL_N", "0"))   # R8-32: pitch_kf warm-up frames before t = 0 (0 = R8-31 behaviour)

def warm_pkf(sc, n, render):
    """R8-32 pre-roll: a separate renderer (same seed -> same pitch phase, no actors) and a separate controller watch the
    bus driving from the start pose at v0 for n frames at t = -n*DT .. -DT; only the PitchKF state is handed over. pitch_est is not
    used by control (pitch_kf / pitch_kf_lp OFF), so the scored run is unchanged."""
    road = sc["road"]
    x, y, p = road.pose(sc["start_s"], W.EGO_D)
    bus = W.Bus(x, y, p, sc["v0"])
    rend = W.Renderer(road, sc["stop_s"], sc["seed"], sc["noise"], [], [], sc.get("crosswalk_s"))
    rend.sidewalks = sc.get("sidewalks", True)
    c = Controller(sc["cruise"], sc["commands"], sc.get("occlusion_limit", True))
    for k in range(n, 0, -1):                     # the mc relative pitch needs ego travel, so the pre-roll bus drives at v0
        cx, cy, _ = bus.camera(); s_front = road.project(cx, cy)[0]
        c.step(render(rend, bus, s_front, -k * C.DT), bus.v)
        bus.step(0.0, 0.0, C.DT)
    return c.pkf

def job(args):
    name, seed, noise = args[:3]
    pre = args[3] if len(args) > 3 else PREROLL_N
    sc = getattr(S, name)(noise)
    if seed is not None:
        sc["seed"] = seed
    st = dict(first={}, series={}, pending=None, ctl=None)
    class Ctl(Controller):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); st["ctl"] = self
            if pre:
                self.pkf = warm_pkf(sc, pre, orig)
            if INIT_K:
                self.pkf = VPInitKF(self.pkf, self.lane)
    orig = W.Renderer.render
    def render(self, bus, s_front, t):
        if st["pending"] is not None and st["ctl"] is not None:          # pitch_est of the previous frame is ready now
            st["pending"]["p_kf"] = st["ctl"].pitch_est
        img = orig(self, bus, s_front, t)
        g = M._gray(img); cam = bus.camera()
        cur = {}
        for i, car in enumerate(self.cars):
            b = gt_box(self, cam, car)
            if b is None:
                continue
            Z = car.s - s_front
            if b[3] - b[1] >= 8 and 0 < Z <= 45 and b[0] >= 0 and b[2] < C.IMG_W and b[3] < C.IMG_H - 1:
                st["first"].setdefault(i, t)
                if t - st["first"][i] <= max(WINDOWS) + 1e-6:
                    cur[i] = M.band_edge_row(g, b)
        rec = dict(t=t, v=bus.v, p_true=self.pitch, p_kf=None, yb=cur)
        for i in cur:
            st["series"].setdefault(i, []).append(rec)
        st["pending"] = rec
        if st["first"] and len(st["first"]) == len(self.cars) and all(t - f > max(WINDOWS) + 0.11 for f in st["first"].values()):
            raise Done()
        return img
    W.Renderer.render = render
    try:
        E.run(sc, controller_cls=Ctl)
    except Done:
        pass
    finally:
        W.Renderer.render = orig
    out = {}
    for i, recs in st["series"].items():
        rows = []
        for a, b in zip(recs, recs[1:]):
            ya, yb_ = a["yb"].get(i), b["yb"].get(i)
            if ya is None or yb_ is None or round(b["t"] - a["t"], 3) != round(C.DT, 3):
                continue
            row = [round(b["t"] - st["first"][i], 3)]
            for var in VARIANTS:
                pa, pb = {"none": (0.0, 0.0), "oracle": (a["p_true"], b["p_true"]), "pitch_kf": (a["p_kf"], b["p_kf"])}[var]
                if pa is None or pb is None:
                    row.append(None); continue
                ca, cb = ya + C.F * math.tan(pa), yb_ + C.F * math.tan(pb)   # band row in the pitch-0 image
                if cb <= C.CY + 2:
                    row.append(None); continue
                own = (cb - ca) - M.static_shift(cb, b["v"])
                Z = C.F * C.CAM_H / (cb - C.CY)
                row.append(float(-own / C.DT * Z * Z / (C.F * C.CAM_H)))
            rows.append(row)
        out[str(i)] = rows
    return dict(scenario=name, seed=sc["seed"], noise=noise, moving=SCEN[name], cars=out)

def main():
    jobs = [(n, s, z, PREROLL_N) for n in SCEN for s in SEEDS for z in (False, True)]
    with Pool(int(os.environ.get("POOL", "8"))) as p:
        res = p.map(job, jobs)
    table = []
    for noise in (False, True):
        for T in WINDOWS:
            row = dict(noise="ON" if noise else "OFF", T=T)
            for k, var in enumerate(VARIANTS, start=1):
                pos, neg = [], []
                for r in res:
                    if r["noise"] != noise:
                        continue
                    for rows in r["cars"].values():
                        v = [x[k] for x in rows if x[0] <= T and x[k] is not None]
                        (pos if r["moving"] else neg).append(abs(float(np.mean(v))) if v else None)
                row[var] = None if auc(pos, neg) is None else round(auc(pos, neg), 3)
                row[var + "_med"] = tuple(round(float(np.median([x for x in L if x is not None])), 2) if any(x is not None for x in L) else None for L in (pos, neg))
                row[var + "_n"] = f"{sum(x is not None for x in pos)}/{len(pos)} vs {sum(x is not None for x in neg)}/{len(neg)}"
            table.append(row)
    out = os.path.join(ROOT, "reports", "r8", "r833" if INIT_K else ("r832" if PREROLL_N else "r831")); os.makedirs(out, exist_ok=True)
    fn = f"parked_cues_pitch_vpinit{INIT_K}.json" if INIT_K else (f"parked_cues_pitch_preroll{PREROLL_N}.json" if PREROLL_N else "parked_cues_pitch.json")
    json.dump(dict(runs=res, table=table, preroll_n=PREROLL_N, init_k=INIT_K), open(os.path.join(out, fn), "w"), indent=0)
    for r in table:
        print(r)

if __name__ == "__main__":
    main()
