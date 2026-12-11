"""R33-D offline lateral regression gate (helper; the test is tests/test_replay_gate.py). Replays the lateral pipeline
from logged cues (tests/replay_set/lateral.csv.gz) open loop: LatFilter(r31=True) fed with the fit est, lane conf,
d_R(10) (YOLOP fs_dr10, else lr_d10, else colour fs_dr10c), yellow y8, pair width, odometry yaw and v. Scores
|e - gt_lat_cam_m| per window: median and share above 1.5 m ("wrong lane" rate). Windows: each run's LANE+REACQ frames,
the route_ppt bus-stop stretch s 340-405 per run (the R28-R31 stuck zone), and all runs per junction state. The raw
fit est is scored next to the filter so a change in either shows up."""
import csv, gzip, math
from collections import defaultdict
import numpy as np

WRONG_M = 1.5
BUSSTOP = (340.0, 405.0)


def _f(x):
    return None if x in ("", None) else float(x)


def load(path):
    runs = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            runs[r["run"]].append(r)
    return runs


def replay(R):
    from road_vision.perception import latfilter as LF
    lf = LF.LatFilter(r31=True, edge_e=True)
    out, prev, jp = [], None, None
    for r in R:
        t, v = float(r["t"]), _f(r["v"]) or 0.0
        dt = 0.05 if prev is None else max(t - prev, 1e-3); prev = t
        j = _f(r["jpsi_deg"])
        dpsi = 0.0 if (j is None or jp is None) else math.radians(j - jp)
        jp = j if j is not None else jp
        d10 = next((_f(r[k]) for k in ("fs_dr10", "lr_d10", "fs_dr10c") if r[k] != ""), None)
        e = lf.step(v, dpsi, dt, r["junction"], _f(r["est"]), _f(r["lane_conf"]) or 0.0, d10, _f(r["yellow_y8"]),
                    _f(r["lf_pw"]))[0]
        out.append(e)
    return out


def _stat(err):
    a = np.abs(np.asarray([x for x in err if x is not None], float))
    if not len(a):
        return None
    return dict(med=round(float(np.median(a)), 3), wrong=round(float(np.mean(a > WRONG_M)), 3), n=int(len(a)))


def metrics(path):
    runs = load(path)
    res, by_state = {}, defaultdict(lambda: defaultdict(list))
    for run, R in sorted(runs.items()):
        e = replay(R)
        g = [_f(r["gt_lat_cam_m"]) for r in R]
        fit = [_f(r["est"]) for r in R]
        mov = [(_f(r["v"]) or 0.0) > 0.5 for r in R]
        lane = [i for i, r in enumerate(R) if mov[i] and r["junction"] in ("LANE", "REACQ")]
        for name, src in (("filter", e), ("fit", fit)):
            st = _stat([src[i] - g[i] for i in lane if src[i] is not None and g[i] is not None])
            if st:
                res[f"{run}|lane|{name}"] = st
            if "route_ppt" in run and R[0]["s"] != "":
                bs = [i for i in lane if BUSSTOP[0] <= float(R[i]["s"]) <= BUSSTOP[1]]
                st = _stat([src[i] - g[i] for i in bs if src[i] is not None and g[i] is not None])
                if st and st["n"] >= 20:
                    res[f"{run}|busstop|{name}"] = st
            for i, r in enumerate(R):
                if mov[i] and src[i] is not None and g[i] is not None:
                    by_state[name][r["junction"]].append(src[i] - g[i])
    for name, d in by_state.items():
        for k, err in d.items():
            st = _stat(err)
            if st:
                res[f"ALL|{k}|{name}"] = st
    return res
