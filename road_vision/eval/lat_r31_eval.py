"""R31 open-loop replay of LatFilter(r31=True) on the R30 route_ppt frames (est = est_fit, the raw fit; R30 is the first
round that logs it). GT only for scoring. Window = route s 340-405 (bus-stop zone, s from eval/busstop_r31_eval.py)."""
import glob, math, sys
import numpy as np
from road_vision.perception import latfilter as LF
from eval.busstop_r31_eval import load, f


def replay(R, edge_e=True, src="fs_dr10", est_key="est_fit"):
    lf = LF.LatFilter(r31=True, edge_e=edge_e)
    out, prev, jp = [], None, None
    for r in R:
        t, v = float(r["t"]), f(r["v"]) or 0.0
        dt = 0.05 if prev is None else t - prev; prev = t
        j = f(r["jpsi_deg"])
        dpsi = 0.0 if (j is None or jp is None) else math.radians(j - jp); jp = j if j is not None else jp
        d10 = f(r.get(src)) if src != "both" else (f(r.get("fs_dr10")) if r.get("fs_dr10") else f(r.get("fs_dr10c")))
        e, sd, psi, W, acc = lf.step(v, dpsi, dt, r["junction"], f(r[est_key]), f(r["lane_conf"]) or 0.0, d10,
                                     f(r["yellow_y8"]), f(r.get("lf_pw")))
        out.append((e, sd))
    return out


def stat(a):
    a = np.abs(np.array([x for x in a if x is not None]))
    return "-" if not len(a) else f"{np.median(a):.2f} / {100 * np.mean(a > 1.5):.0f}%"


if __name__ == "__main__":
    cfgs = [("est_fit", None), ("logged lf_e", None), ("r31 no edge rule, YOLOP", (False, "fs_dr10")),
            ("r31 edge rule, YOLOP", (True, "fs_dr10")), ("r31 edge rule, color", (True, "fs_dr10c"))]
    files = sorted(glob.glob("reports/carla_laptop/r30/data/*route_ppt*_frames.csv"))
    print("## bus-stop window s 340-405 (moving), |e - gt_cam| median / >1.5 m; LANE/REACQ frames, filter output where given")
    print("| run | " + " | ".join(c for c, _ in cfgs) + " |")
    print("|---|" + "---|" * len(cfgs))
    allst = {c: {k: [] for k in ("LANE", "HOLD", "TURN", "REACQ")} for c, _ in cfgs}
    for fn in files:
        R, t, v, s, js = load(fn)
        res = {}
        for c, cfg in cfgs:
            if cfg is None:
                key = "est_fit" if c == "est_fit" else "lf_e"
                res[c] = [f(r[key]) if r.get(key) not in (None, "") else None for r in R]
            else:
                res[c] = [e for e, sd in replay(R, *cfg)]
        row = []
        for c, _ in cfgs:
            e = res[c]
            if s is not None:
                idx = [i for i in range(len(R)) if 340 <= s[i] <= 405 and v[i] > 0.5 and R[i]["junction"] in ("LANE", "REACQ")]
                row.append(stat([e[i] - f(R[i]["gt_lat_cam_m"]) if e[i] is not None else None for i in idx]))
            for i, r in enumerate(R):
                if e[i] is not None and r["junction"] in allst[c]:
                    allst[c][r["junction"]].append(e[i] - f(r["gt_lat_cam_m"]))
        print(f"| {fn.split('/')[-1][:-11]} | " + (" | ".join(row) if row else "no s anchor") + " |")
    print("## whole runs by state (6 R30 runs; filter frames only, no est substitution)")
    print("| state | " + " | ".join(c for c, _ in cfgs) + " |")
    print("|---|" + "---|" * len(cfgs))
    for k in ("LANE", "HOLD", "TURN", "REACQ"):
        print(f"| {k} | " + " | ".join(stat(allst[c][k]) for c, _ in cfgs) + " |")
    print("## R28 bus-stop window s 340-405 (est = logged est_lat_m, which is e_curb when lr_on: proxy; d_R = lr_d10 YOLOP)")
    print("| run | logged est | r31 no edge rule | r31 edge rule |")
    print("|---|---|---|---|")
    for fn in sorted(glob.glob("reports/carla_laptop/r28/data/*route_ppt*_frames.csv")):
        R, t, v, s, js = load(fn)
        if s is None or s[-1] < 345:
            continue
        idx = [i for i in range(len(R)) if 340 <= s[i] <= 405 and v[i] > 0.5 and R[i]["junction"] in ("LANE", "REACQ")]
        row = [stat([f(R[i]["est_lat_m"]) - f(R[i]["gt_lat_cam_m"]) for i in idx])]
        for ee in (False, True):
            e = [x for x, _ in replay(R, ee, "lr_d10", "est_lat_m")]
            row.append(stat([e[i] - f(R[i]["gt_lat_cam_m"]) if e[i] is not None else None for i in idx]))
        print(f"| {fn.split('/')[-1][:-11]} | " + " | ".join(row) + " |")
