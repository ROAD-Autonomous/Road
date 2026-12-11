"""R36 item 3 offline evidence: replay the R35 g4 frames.csv (route_ppt 330-420 x20, F31 + lat_head r18, every 2nd frame)
through road_vision.perception.latfilter.LatFilter(r31=True) open-loop, with lat_head_gate 0 (R35) and 1.0 m (R36), and
score the filter e against the GT camera offset. Open loop: the logged inputs came from the ungated closed loop, so this
shows the estimate, not the trajectory the gate would have produced. Offline / CARLA 미검증.
  python -m eval.r36_lh_gate_replay reports/carla_laptop/r35/data/g4 [--est est_fit (default: the fit the filter saw; replay = logged lf_e within 0.017 m median at gate 0)] [--json out.json]"""
import argparse, csv, glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from road_vision.perception.latfilter import LatFilter


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def replay(rows, gate, est_col="est_fit", s_lo=340.0, s_hi=405.0, sd_psi=0.0):
    lf = LatFilter(r31=True); lf.lh_gate = gate
    jp0, t0, out = None, None, []
    for r in rows:
        t, v, jp = f(r["t"]), f(r["v"]) or 0.0, f(r["jpsi_deg"])
        dt = 0.05 if t0 is None or t is None else max(1e-3, t - t0); t0 = t
        dpsi = 0.0 if (jp is None or jp0 is None) else math.radians(jp - jp0); jp0 = jp
        js = r.get("jn_state") or "LANE"
        if (r.get("lane_change") or "IDLE") != "IDLE":
            js = "TURN"
        lh = f(r.get("lh_e"))
        cnn = None if lh is None else dict(e=lh, sd_e=f(r.get("lh_sd")) or 0.0, psi=f(r.get("lh_psi")), sd_psi=sd_psi)
        conf = f(r.get("lane_conf")) or 0.0
        e, sd, psi, W, acc = lf.step(v, dpsi, dt, js, f(r.get(est_col)), conf, f(r.get("fs_dr10")), f(r.get("yellow_y8")),
                                     f(r.get("lf_pw")), cnn=cnn)
        s, gt = f(r.get("route_s")), f(r.get("gt_lat_cam_m"))
        if s is not None and s_lo <= s <= s_hi and gt is not None:
            out.append(dict(s=s, gt=gt, e=e, e_log=f(r.get("lf_e")), lh=lh, est=f(r.get(est_col)), lhg=lf.lhg))
    return out


def med(a):
    a = [x for x in a if x is not None]
    return None if not a else round(float(np.median(np.abs(a))), 3)


def summary(fr):
    err = [None if x["e"] is None else x["e"] - x["gt"] for x in fr]
    return dict(n=len(fr), e_med=med(err), e_gt1=None if not fr else round(float(np.mean([abs(x) > 1.0 for x in err if x is not None])), 3),
                log_e_med=med([None if x["e_log"] is None else x["e_log"] - x["gt"] for x in fr]),
                lh_med=med([None if x["lh"] is None else x["lh"] - x["gt"] for x in fr]),
                est_med=med([None if x["est"] is None else x["est"] - x["gt"] for x in fr]),
                gated_share=None if not fr else round(float(np.mean([x["lhg"] for x in fr])), 3))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--est", default="est_fit")
    ap.add_argument("--gates", default="0,1.0"); ap.add_argument("--json")
    a = ap.parse_args(argv)
    seg = {}
    for p in sorted(glob.glob(os.path.join(a.dir, "seg_*.csv"))):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r.get("dump"):
                seg[os.path.basename(os.path.normpath(r["dump"].replace("\\", "/")))] = r.get("result")
    res = {}
    for g in (float(x) for x in a.gates.split(",")):
        allf, fail, sanity = [], [], []
        for p in sorted(glob.glob(os.path.join(a.dir, "dump_*_frames.csv"))):
            fr = replay(list(csv.DictReader(open(p, encoding="utf-8"))), g, a.est)
            allf += fr
            name = os.path.basename(p)[:-len("_frames.csv")]
            if seg.get(name) not in (None, "pass"):
                fail += fr
            if g == 0:
                sanity += [abs(x["e"] - x["e_log"]) for x in fr if x["e"] is not None and x["e_log"] is not None]
        res[f"gate_{g:g}"] = dict(all=summary(allf), failing_reps=summary(fail))
        if g == 0 and sanity:
            res["replay_vs_logged_lf_e_med_abs"] = round(float(np.median(sanity)), 3)
    res["failing_reps"] = sum(1 for v in seg.values() if v not in (None, "pass")); res["reps"] = len(seg)
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
