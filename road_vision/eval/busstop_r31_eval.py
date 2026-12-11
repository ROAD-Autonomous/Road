"""R31 offline fact check of the route_ppt bus-stop zone (route s ~ 370-415). GT is used here only for scoring.
route s per frame = odometry (sum v dt) anchored at stop2: s(t_stop) = 259 - d_left_m from the run json."""
import ast, csv, glob, json, sys
import numpy as np


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load(fn):
    R = list(csv.DictReader(open(fn)))
    js = json.load(open(fn.replace("_frames.csv", ".json")))["results"][0]
    stops = js["stops"] if isinstance(js["stops"], list) else ast.literal_eval(js["stops"])
    st = [x for x in stops if x["id"] == "stop2" and x.get("t_stop") is not None]
    t = np.array([float(r["t"]) for r in R]); v = np.array([f(r["v"]) or 0.0 for r in R])
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))])
    if st:
        s += (259.0 - (st[0].get("d_left_m") or 0.0)) - np.interp(st[0]["t_stop"], t, s)
    else:
        s = None
    return R, t, v, s, js


def window(fn, a=370.0, b=415.0):
    R, t, v, s, js = load(fn)
    if s is None:
        return None
    m = (s >= a) & (s <= b)
    if not m.any():
        return dict(reached=False)
    idx = np.where(m)[0]
    gl = np.array([f(R[i]["gt_lat_m"]) for i in idx]); gc = np.array([f(R[i]["gt_lat_cam_m"]) for i in idx])
    ef = [f(R[i].get("est_fit")) if R[i].get("est_fit") not in (None, "") else f(R[i]["est_lat_m"]) for i in idx]
    err = np.array([e - g for e, g in zip(ef, gc) if e is not None and g is not None])
    br = {}
    for i in idx:
        k = R[i]["brake_reason"] or "-"
        br[k] = br.get(k, 0) + 1
    js_ = {}
    for i in idx:
        js_[R[i]["junction"]] = js_.get(R[i]["junction"], 0) + 1
    passed = s[-1] > b + 5
    sub = (s >= 385) & (s <= 405)
    gl_sub = np.array([f(R[i]["gt_lat_m"]) for i in np.where(sub)[0]])
    return dict(reached=True, passed=passed, s_end=round(float(s[-1]), 1), t_in=round(float(t[idx[0]]), 1),
                dur=round(float(t[idx[-1]] - t[idx[0]]), 1), v_mean=round(float(v[idx].mean()), 2), v_min=round(float(v[idx].min()), 2),
                gl_385_405=(round(float(np.median(gl_sub)), 2), round(float(gl_sub.min()), 2), round(float(gl_sub.max()), 2)) if len(gl_sub) else None,
                gl_min=round(float(np.nanmin(gl)), 2), est_err_med=round(float(np.median(err)), 2) if len(err) else None,
                est_err_385_405=None, brake=br, states=js_, end=js.get("aborted"))


if __name__ == "__main__":
    sets = sys.argv[1:] or ["r28", "r29", "r30"]
    print("| run | reached | passed | s_end | t in | dur s | v mean/min | gl 385-405 med/min/max | gl min | est-gt cam med | brakes | states |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rd in sets:
        for fn in sorted(glob.glob(f"reports/carla_laptop/{rd}/data/*route_ppt*_frames.csv")):
            w = window(fn)
            name = rd + " " + fn.split("/")[-1][:-11]
            if w is None:
                print(f"| {name} | no stop2 anchor |"); continue
            if not w["reached"]:
                print(f"| {name} | no |"); continue
            print(f"| {name} | yes | {w['passed']} | {w['s_end']} | {w['t_in']} | {w['dur']} | {w['v_mean']}/{w['v_min']} | {w['gl_385_405']} | {w['gl_min']} | "
                  f"{w['est_err_med']} | {w['brake']} | {w['states']} |")
