"""R34-7 frame set (offline): every logged CARLA camera frame on the box whose route position can be recovered, with
the GT intersection type of the junction ahead (jt_gt.py, scoring only).
Images: raw frames (/workspace/lathead_data/raw, R33-E copies) and the window overlays reports/carla_laptop/r2*/win
(drawn lane fits + a text box over the sky; flagged kind=overlay). Route s per frame = odometry (trapezoid v dt) of the
run's frames.csv, anchored once: a stop's t_stop (s = stop s - d_left), else its t_approach (s = stop s - 60 m, the
StopManager APPROACH_M on GT odometry), else t=0 at the start stop (r14 dump that ended before stop2).
Class per frame (camera s): 'approach' = the next junction's s_in is 8-30 m ahead -> its type / open branches;
'none' = no junction s_in within 0-50 m ahead and not inside one (s_out passed); other frames are left out.
Writes research/junction_type/frames.csv (paths are box paths; images are not copied or modified)."""
import ast, csv, glob, hashlib, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import jt_gt as J

LAP = "/workspace/lathead_data"
XODR = "/workspace/road_bus_app/tools/Town10HD.xodr"
AHEAD = (5.0, 35.0)
NONE_M = 45.0
APPROACH_M = 60.0


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def data_index():
    """md5 of every reports/carla_laptop/*/data/*_frames.csv -> (path, json path)."""
    out = {}
    for p in glob.glob(os.path.join(ROOT, "reports", "carla_laptop", "*", "data", "*_frames.csv")):
        out[md5(p)] = (p, p.replace("_frames.csv", ".json"))
    return out


def stop_s_of(route):
    from carla_bridge import adapter as A
    from eval import carla_route as CR
    from eval.carla_segment import LEAD_FULL
    rf = os.path.join(ROOT, "carla_bridge", route + ".json")
    pts_xy, cfg, _ = CR.load_ppt(rf)
    pts, n = CR.loop_points(pts_xy, 1, LEAD_FULL); r = A.RouteFrame(pts); s0 = float(r.s[n])
    return {k: v - s0 for k, v in CR.stop_route_s(r, cfg, 1, n, CR.stop_order(rf))}


def odometry(fc, stops, stop_s):
    R = list(csv.DictReader(open(fc)))
    t = np.array([float(r["t"]) for r in R]); v = np.array([f(r["v"]) or 0.0 for r in R])
    s = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    how = "t0"
    for st in stops:
        if st.get("t_stop") is not None and st["id"] in stop_s:
            s += (stop_s[st["id"]] - (st.get("d_left_m") or 0.0)) - np.interp(st["t_stop"], t, s); how = "t_stop:" + st["id"]; break
    else:
        for st in stops:
            if st.get("t_approach") is not None and st["id"] in stop_s:
                s += (stop_s[st["id"]] - APPROACH_M) - np.interp(st["t_approach"], t, s); how = "t_approach:" + st["id"]; break
    return t, s, how


def route_of(name):
    return "route9" if "route9" in name else "route_ppt"


def main():
    from carla_bridge import route_gen as RG
    net = RG.Net(XODR)
    passes = {r: J.route_passes(net, os.path.join(ROOT, "carla_bridge", r + ".json"), XODR) for r in ("route_ppt", "route9")}
    stop_s = {r: stop_s_of(r) for r in passes}
    idx = data_index()
    runs = {}                                            # frames.csv path -> dict(run, route, t, s, how)

    def run_for(fc, json_hint=None, name_hint=None):
        if fc in runs:
            return runs[fc]
        hit = idx.get(md5(fc))
        if hit is not None:
            name = os.path.relpath(hit[0], os.path.join(ROOT, "reports", "carla_laptop")).replace("_frames.csv", "")
            js = json.load(open(hit[1]))["results"][0]
        elif json_hint is not None:
            name = name_hint
            js = next(r for r in json.load(open(json_hint))["results"] if r.get("scenario") == name_hint.split("/")[-1])
        else:
            runs[fc] = None; return None
        stops = js.get("stops") or []
        stops = stops if isinstance(stops, list) else ast.literal_eval(stops)
        route = route_of(name)
        t, s, how = odometry(fc, stops, stop_s[route])
        runs[fc] = dict(run=name, route=route, t=t, s=s, how=how)
        return runs[fc]

    items = []
    for p in sorted(glob.glob(os.path.join(LAP, "raw", "**", "raw_*.png"), recursive=True)):
        d = os.path.dirname(p)
        fc = os.path.join(d, "frames.csv")
        if not os.path.exists(fc):
            continue
        hint = None
        if "/r14z/" in p:
            hint = (os.path.join(LAP, "raw", "r14z", "carla_20261124_014958.json"),
                    "r14z/" + ("route_ppt_noridge" if "noridge" in d else "route_ppt"))
        items.append((p, "raw", fc, hint))
    for p in sorted(glob.glob(os.path.join(ROOT, "reports", "carla_laptop", "r2*", "win", "*", "*", "overlay_*.png"))):
        fc = os.path.join(os.path.dirname(os.path.dirname(p)), "frames.csv")
        if os.path.exists(fc):
            items.append((p, "overlay", fc, None))
    rows, skipped = [], 0
    for p, kind, fc, hint in items:
        rr = run_for(fc, *(hint or (None, None)))
        if rr is None:
            skipped += 1; continue
        tt = float(re.search(r"_(\d+\.\d+)\.png$", p).group(1))
        sc = float(np.interp(tt, rr["t"], rr["s"]))
        ahead = [(a - sc, b, cmd, ty, op, jid) for a, b, cmd, ty, op, jid in passes[rr["route"]] if ty is not None]
        nxt = min((x for x in ahead if x[0] >= 0), default=None, key=lambda x: x[0])
        inside = any(a - sc < 0 <= b - sc for a, b, *_ in [(x[0] + sc, x[1], 0) for x in ahead])
        if nxt is not None and AHEAD[0] <= nxt[0] <= AHEAD[1]:
            cls, opts, cmd, dist, jid = nxt[3], nxt[4], nxt[2], nxt[0], nxt[5]
        elif (nxt is None or nxt[0] > NONE_M) and not inside:
            cls, opts, cmd, dist, jid = "none", "S", "", (nxt[0] if nxt else ""), ""
        else:
            continue
        rows.append(dict(path=p, kind=kind, run=rr["run"], route=rr["route"], anchor=rr["how"], t=tt, s=round(sc, 1),
                         jt=cls, opts=opts, cmd=cmd, jid=jid, dist=round(dist, 1) if dist != "" else ""))
    dup = {}
    for r in rows:                                          # raw + overlay of the same run/t: keep the raw one
        k = (r["run"], r["t"])
        if k not in dup or r["kind"] == "raw":
            dup[k] = r
    rows = sorted(dup.values(), key=lambda r: (r["run"], r["t"]))
    out = os.path.join(HERE, "frames.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(f"{out}: {len(rows)} frames from {len({r['run'] for r in rows})} runs ({skipped} images without a run match)")
    print("  type:", dict(Counter(r["jt"] for r in rows)))
    print("  kind:", dict(Counter(r["kind"] for r in rows)))
    print("  anchors:", dict(Counter(v["how"].split(":")[0] for v in runs.values() if v)))


if __name__ == "__main__":
    main()
