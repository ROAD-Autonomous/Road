"""R28-prep offline: lat_ref=curb switching replayed on logged frames.csv (fs_dr10 = YOLOP d_R at X 10 m straight ahead,
est, conf, junction, nav_turn, yellow_y8). route_s ~ integral(v dt) + 47 (research/CURVE_REF.md). W learned online
GT-free (prior W0). GT only for scoring. Offline, CARLA 미검증."""
import csv, glob, re, sys
import numpy as np
from road_vision.perception.curbref import CurbRef

B = "reports/carla_laptop/"
RUNS = sorted(glob.glob(B + "r25/data/fsy_route_ppt_*_frames.csv")) + sorted(glob.glob(B + "r26/data/fsc_route_ppt_*_frames.csv"))
S0, S1, S2 = 259.0, 320.0, 460.0


def f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def navd(s):
    m = re.search(r"/(-?[\d.]+)", s or "")
    return float(m.group(1)) if m else None


def replay(path, **kw):
    cr, s, tp, out = CurbRef(**kw), 47.0, None, []
    for r in csv.DictReader(open(path)):
        t, v = float(r["t"]), float(r["v"])
        if tp is not None:
            s += v * (t - tp)
        tp = t
        est, conf, gt = f(r["est_lat_m"]), f(r["lane_conf"]) or 0.0, float(r["gt_lat_cam_m"])
        ref, on, ec = cr.step(r["junction"], est, conf, f(r["fs_dr10"]), navd(r["nav_turn"]), f(r["yellow_y8"]))
        out.append(dict(t=t, s=s, js=r["junction"], est=est, conf=conf, gt=gt, ref=ref, on=on, ec=ec, k=f(r["k_odom"]), W=cr.W))
    return out


def summary(n, **kw):
    tight, straight = [], []
    for p in RUNS:
        for r in replay(p, n=n, **kw):
            if "fsy" in p and S0 <= r["s"] <= S1:
                tight.append(r)
            elif r["js"] == "LANE" and not (S0 <= r["s"] <= S2) and r["k"] is not None and abs(r["k"]) <= 0.03:
                straight.append(r)
    pois = [r for r in tight if r["est"] is not None and r["conf"] >= 0.9 and abs(r["est"] - r["gt"]) >= 1.5]
    fine = [r for r in straight if r["est"] is not None and abs(r["est"] - r["gt"]) < 0.5]
    med = lambda S: float(np.median([abs(r["ref"] - r["gt"]) for r in S if r["ref"] is not None])) if S else float("nan")
    w15 = lambda S: float(np.mean([abs(r["ref"] - r["gt"]) <= 1.5 for r in S if r["ref"] is not None])) * 100
    return dict(n=n, tight=len(tight), recall=f"{sum(r['on'] for r in pois)}/{len(pois)}", tight_on=f"{sum(r['on'] for r in tight)}/{len(tight)}",
                ref_tight=med(tight), ref_tight15=w15(tight), est_tight=float(np.median([abs(r['est'] - r['gt']) for r in tight if r['est'] is not None])),
                fp=f"{sum(r['on'] for r in fine)}/{len(fine)}", straight_on=f"{sum(r['on'] for r in straight)}/{len(straight)}",
                ref_straight=med(straight), est_straight=float(np.median([abs(r['est'] - r['gt']) for r in straight if r['est'] is not None])),
                W_end=[round(replay(p, n=n, **kw)[-1]["W"], 2) for p in RUNS])


if __name__ == "__main__":
    print("| N | tight frames | recall (poisoned conf>=0.9, err>=1.5) | on in tight | ref med (<=1.5 m) tight | est med tight | straight FP (est ok) | on in straights | ref med straight | est med straight |")
    for n in (1, 3, 5, 10, 20):
        d = summary(n)
        print(f"| {n} | {d['tight']} | {d['recall']} | {d['tight_on']} | {d['ref_tight']:.2f} ({d['ref_tight15']:.0f}%) | {d['est_tight']:.2f} | {d['fp']} | {d['straight_on']} | {d['ref_straight']:.3f} | {d['est_straight']:.3f} |")
    print("W learned at run end:", summary(5)["W_end"])
    for kw in (dict(learn=False), dict(learn=False, w0=2.5), dict(learn=False, w0=3.5), dict(gap=1.0), dict(gap=2.0), dict(d_max_extra=99.0), dict(enter_m=0.0)):
        d = summary(5, **kw)
        print(f"N=5 {kw}: recall {d['recall']} ref tight {d['ref_tight']:.2f} ({d['ref_tight15']:.0f}%) FP {d['fp']} on-straight {d['straight_on']} ref straight {d['ref_straight']:.3f}")
