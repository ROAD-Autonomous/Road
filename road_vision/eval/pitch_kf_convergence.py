"""R8-32 measurement: pitch_kf (R8-17 oscillator Kalman, controller dbg pitch_est from the default mc path; pitch_kf switch
stays OFF so control is unchanged) error vs time since run start, noise ON, same scenarios x 5 seeds as parked_cues.
RMS of (pitch_est - true sim pitch) in bins 0-0.5, 0.5-1, 1-2, 2-4 s. 합성 시뮬, CARLA 미검증."""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from road_vision.control.planner import Controller
from road_vision import config as C
from sim import scenarios as S
from sim import world as W
from eval import evaluator as E
from eval.parked_cues import SCEN, SEEDS, Done
from eval.parked_cues_pitch import warm_pkf
from eval.pitch_init import VPInitKF, INIT_K
PREROLL_N = int(os.environ.get("PREROLL_N", "0"))

BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0))

def job(args):
    name, seed = args
    sc = getattr(S, name)(True)
    if seed is not None:
        sc["seed"] = seed
    st = dict(ctl=None, prev=None, err=[], vp=[])
    class Ctl(Controller):
        def __init__(self, *a, **k):
            super().__init__(*a, **k); st["ctl"] = self
            if PREROLL_N:
                self.pkf = warm_pkf(sc, PREROLL_N, orig)
            if INIT_K:
                self.pkf = VPInitKF(self.pkf, self.lane)
    orig = W.Renderer.render
    def render(self, bus, s_front, t):
        if st["prev"] is not None and st["ctl"] is not None and st["ctl"].pitch_est is not None:
            st["err"].append((st["prev"][0], math.degrees(st["ctl"].pitch_est - st["prev"][1])))
            vy = st["ctl"].lane.vp_raw
            if vy is not None and st["prev"][0] < 0.5:
                st["vp"].append(math.degrees(math.atan((C.CY - vy) / C.F)) - math.degrees(st["prev"][1]))
        if t > BINS[-1][1]:
            raise Done()
        img = orig(self, bus, s_front, t)
        st["prev"] = (t, self.pitch)
        return img
    W.Renderer.render = render
    try:
        E.run(sc, controller_cls=Ctl)
    except Done:
        pass
    finally:
        W.Renderer.render = orig
    return dict(scenario=name, seed=sc["seed"], err=st["err"], vp=st["vp"])

def main():
    with Pool(8) as p:
        res = p.map(job, [(n, s) for n in SCEN for s in SEEDS])
    allerr = [e for r in res for e in r["err"]]
    table = {}
    for lo, hi in BINS:
        e = [x for t, x in allerr if lo <= t < hi]
        table[f"{lo}-{hi} s"] = dict(rms_deg=round(float(np.sqrt(np.mean(np.square(e)))), 3), n=len(e))
    per = {}
    for grp, names in (("s9/s9n", ("s9_cut_in", "s9n_side_pass")), ("s3/s6/s6n", ("s3_occluded", "s6_stop_blocked", "s6n_box_shadow"))):
        per[grp] = {}
        for lo, hi in BINS:
            e = [x for r in res if r["scenario"] in names for t, x in r["err"] if lo <= t < hi]
            per[grp][f"{lo}-{hi} s"] = round(float(np.sqrt(np.mean(np.square(e)))), 3)
    out = os.path.join(ROOT, "reports", "r8", "r833" if INIT_K else "r832"); os.makedirs(out, exist_ok=True)
    fn = f"pitch_kf_convergence_vpinit{INIT_K}.json" if INIT_K else (f"pitch_kf_convergence_preroll{PREROLL_N}.json" if PREROLL_N else "pitch_kf_convergence.json")
    vp = [x for r in res for x in r["vp"]]
    if vp:
        print("vp_raw pitch err 0-0.5 s: rms_deg", round(float(np.sqrt(np.mean(np.square(vp)))), 3), "n", len(vp), "of", sum(1 for t, _ in allerr if t < 0.5))
    json.dump(dict(table=table, per_group=per, runs=res, preroll_n=PREROLL_N, init_k=INIT_K), open(os.path.join(out, fn), "w"), indent=0)
    print(json.dumps(table)); print(json.dumps(per))

if __name__ == "__main__":
    main()
