"""R8-17 (a): RMS of estimated vs true camera pitch over noise-ON scenarios (behaviour unchanged: pitch_kf only logged).
python -m eval.pitch_rms OUT.json [seeds] [opts k=v,..]"""
import json, math, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from eval.evaluator import run
from road_vision.config import CY, F
from eval.sweep import _kv

def job(a):
    i, seed, opts = a
    sc = ALL[i](True)
    if seed is not None:
        sc["seed"] = seed
    sc["opts"] = _kv(opts)
    r = run(sc)
    pl = r["_pitch_log"]
    th = np.array([p[0] for p in pl]); est = np.array([p[4] if p[4] is not None else 0.0 for p in pl])
    v = np.array([p[5] for p in pl]); vp = np.array([math.atan((CY - p[2]) / F) for p in pl])
    d = lambda e, m=slice(None): float(np.degrees(np.sqrt(np.mean(e[m] ** 2)))) if np.any(np.ones_like(e)[m]) else None
    st = v < 0.3
    return dict(sc=r["scenario"], seed=seed, n=len(th), stand=int(st.sum()),
                rms_fixed=d(th), rms_kf=d(est - th), rms_kf_moving=d(est - th, ~st), rms_kf_stand=d(est - th, st) if st.any() else None,
                rms_kf_after2s=d(est[40:] - th[40:]), rms_yh=d(vp - th))

if __name__ == "__main__":
    seeds = [None if s == "base" else int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "base,500,501,502,503").split(",")]
    opts = sys.argv[3] if len(sys.argv) > 3 else ""
    jobs = [(i, s, opts) for i in range(len(ALL)) for s in seeds]
    with Pool(int(os.environ.get("POOL", "8"))) as p:
        res = p.map(job, jobs)
    for r in res:
        print(json.dumps(r))
    allk = lambda k: [r[k] for r in res if r[k] is not None]
    w = np.array([r["n"] for r in res], float)
    pooled = lambda k: float(np.sqrt(np.sum(w * np.array([r[k] for r in res]) ** 2) / w.sum()))
    summ = dict(runs=len(res), pooled_rms_fixed=pooled("rms_fixed"), pooled_rms_kf=pooled("rms_kf"),
                pooled_rms_kf_after2s=pooled("rms_kf_after2s"), worst_run_rms_kf=max(allk("rms_kf")), pooled_rms_yh=pooled("rms_yh"))
    print(json.dumps(summ))
    json.dump(dict(summary=summ, runs=res), open(sys.argv[1], "w"), indent=1)
