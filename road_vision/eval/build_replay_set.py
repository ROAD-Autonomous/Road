"""R33-D: build the offline lateral regression set tests/replay_set/lateral.csv.gz from the laptop dumps
reports/carla_laptop/r28-r31/data/*_frames.csv (raw folders are not in git; the compact set is) and write the current
numbers to tests/replay_set/baseline.json. Per frame: the cues the lateral pipeline consumes (fit est, lane conf, the
three d_R(10) sources, yellow y8, pair width, odometry yaw jpsi, v, junction state) and the GT labels (gt_lat_cam_m,
gt_lat_m), plus route s = odometry anchored at stop2's t_stop (full-lap s; GT only for windowing).
The win/ PNGs are annotated overlays (lines drawn on the image), so the image stage cannot be replayed from them; this
set replays from the logged cues. Raw frames come with carla_run --record (R33-A).
  python -m eval.build_replay_set"""
import ast, csv, glob, gzip, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "replay_set")
PATS = ("r28/data/*_frames.csv", "r29/data/*_frames.csv", "r30/data/*_frames.csv", "r31/data/*_frames.csv")
COLS = ["run", "t", "v", "s", "junction", "jpsi_deg", "est", "est_src", "lane_conf", "fs_dr10", "fs_dr10c", "lr_d10",
        "yellow_y8", "lf_pw", "gt_lat_cam_m", "gt_lat_m"]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def stop2_full_s(name):
    from carla_bridge import adapter as A
    from eval import carla_route as CR
    from eval.carla_segment import LEAD_FULL
    rf = os.path.join(ROOT, "carla_bridge", name + ".json")
    pts_xy, stops_cfg, _ = CR.load_ppt(rf)
    pts, n = CR.loop_points(pts_xy, 1, LEAD_FULL)
    return dict(CR.stop_route_s(A.RouteFrame(pts), stops_cfg, 1, n, CR.stop_order(rf)))["stop2"]


def odo_s(R, js, s2):
    stops = js["stops"] if isinstance(js["stops"], list) else ast.literal_eval(js["stops"])
    st = [x for x in stops if x["id"] == "stop2" and x.get("t_stop") is not None]
    t = np.array([float(r["t"]) for r in R]); v = np.array([f(r["v"]) or 0.0 for r in R])
    s = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    if not st:
        return None
    return s + (s2 - (st[0].get("d_left_m") or 0.0)) - np.interp(st[0]["t_stop"], t, s)


def rnd(x, n=3):
    return "" if x is None else f"{x:.{n}f}".rstrip("0").rstrip(".")


def build():
    S2 = {n: stop2_full_s(n) for n in ("route_ppt", "route9")}
    rows = []
    for pat in PATS:
        for fn in sorted(glob.glob(os.path.join(ROOT, "reports", "carla_laptop", pat))):
            R = list(csv.DictReader(open(fn)))
            if not R or "gt_lat_cam_m" not in R[0]:
                continue
            js = json.load(open(fn.replace("_frames.csv", ".json")))["results"][0]
            name = "route9" if "route9" in fn else "route_ppt"
            s = odo_s(R, js, S2[name])
            run = fn.split("carla_laptop/")[1].replace("/data/", "/").replace("_frames.csv", "")
            has_fit = "est_fit" in R[0]
            for i, r in enumerate(R):
                est, src = (f(r.get("est_fit")), "fit") if has_fit else (f(r.get("est_lat_m")), "est_lat_m")
                rows.append([run, rnd(f(r["t"])), rnd(f(r["v"])), "" if s is None else rnd(float(s[i]), 2), r["junction"],
                             rnd(f(r.get("jpsi_deg"))), rnd(est), src, rnd(f(r.get("lane_conf"))), rnd(f(r.get("fs_dr10"))),
                             rnd(f(r.get("fs_dr10c"))), rnd(f(r.get("lr_d10"))), rnd(f(r.get("yellow_y8"))),
                             rnd(f(r.get("lf_pw"))), rnd(f(r["gt_lat_cam_m"])), rnd(f(r["gt_lat_m"]))])
    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(OUT, "lateral.csv.gz"), "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(COLS); w.writerows(rows)
    from tests.replay_gate import metrics
    base = metrics(os.path.join(OUT, "lateral.csv.gz"))
    json.dump(base, open(os.path.join(OUT, "baseline.json"), "w"), indent=1, sort_keys=True)
    return len(rows), base


if __name__ == "__main__":
    n, base = build()
    print(f"{n} frames -> {OUT}/lateral.csv.gz ({os.path.getsize(os.path.join(OUT, 'lateral.csv.gz')) / 1e6:.2f} MB)")
    for k in sorted(base):
        print(k, base[k])
