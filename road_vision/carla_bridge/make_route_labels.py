"""R33 authoring tool (offline, map allowed here only): routes/<route>.yaml from the route json + Town10HD.xodr.
  python -m carla_bridge.make_route_labels [--xodr PATH]
Stops: order of the route file (start stop = lap end, listed last), s_m = route distance from the start stop (first-pass
projection, eval.carla_route.stop_route_s) rounded to ROUND_M. Intersections: route stretches within TOL m of an xodr
junction road (>= 8 m long), command from the heading change through it (|dh| < 30 deg = S); an intersection belongs
to the leg its midpoint is in (route9 stop8 sits at the mouth of the next right turn). Lane changes:
eval.carla_route.route_lane_changes / lc_nav_hints (start announced so the change ends before the next turn).
The runtime reads only the yaml (road_vision/nav/route_label.py)."""
import argparse, json, math, os
import xml.etree.ElementTree as ET
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
XODR = "/workspace/road_bus_app/tools/Town10HD.xodr"
TOL, MIN_LEN, ROUND_M = 4.0, 8.0, 5


def _r(x):
    return int(ROUND_M * round(float(x) / ROUND_M))


def sample_geom(g, ds=1.0):
    x, y, h, L = (float(g.get(k)) for k in ("x", "y", "hdg", "length"))
    arc = g.find("arc")
    k = float(arc.get("curvature")) if arc is not None else 0.0
    out = []
    for s in np.arange(0.0, L + 1e-6, ds):
        if abs(k) < 1e-9:
            out.append((x + s * math.cos(h), y + s * math.sin(h), h))
        else:
            out.append((x + (math.sin(h + k * s) - math.sin(h)) / k, y - (math.cos(h + k * s) - math.cos(h)) / k, h + k * s))
    return out


def junction_roads(xodr):
    """{junction id: [N x 3 (x, y, heading) arrays]} in the route json frame (y = -xodr y, CARLA left-handed)."""
    J = {}
    for r in ET.parse(xodr).getroot().findall("road"):
        jid = r.get("junction")
        if jid == "-1":
            continue
        pts = np.array([p for g in r.find("planView").findall("geometry") for p in sample_geom(g)])
        pts[:, 1] *= -1; pts[:, 2] *= -1
        J.setdefault(jid, []).append(pts)
    return J


def wrapd(a):
    return (a + 180.0) % 360.0 - 180.0


def cmd_of(dh):                    # CARLA frame: a left turn DEcreases the heading
    return "S" if abs(dh) < 30 else ("L" if dh < 0 else "R")


def junction_passes(P, s, J):
    hd = np.degrees(np.arctan2(np.gradient(P[:, 1]), np.gradient(P[:, 0])))
    out = []
    for jid, roads in J.items():
        allp = np.vstack(roads)
        dist = np.min(np.hypot(P[:, None, 0] - allp[None, :, 0], P[:, None, 1] - allp[None, :, 1]), axis=1)
        inside = dist < TOL
        i = 0
        while i < len(P):
            if not inside[i]:
                i += 1; continue
            j = i
            while j + 1 < len(P) and inside[j + 1]:
                j += 1
            if s[j] - s[i] > MIN_LEN:
                a, b = max(i - 3, 0), min(j + 3, len(P) - 1)
                dh = wrapd(hd[b] - hd[a])
                out.append(dict(j=jid, s_in=float(s[i]), s_out=float(s[j]), cmd=cmd_of(dh), dh=round(float(dh), 1)))
            i = j + 1
    return sorted(out, key=lambda r: r["s_in"])


def shelter_props():
    """Bus-stop shelter props known from the route files (route_ppt.json assets *BusStop*): [(name, x, y)].
    (R34 generated routes pass their own static.prop.busstop list to build(props=...).)"""
    out = []
    for name in ("route_ppt", "route9"):
        for st in json.load(open(os.path.join(HERE, name + ".json"), encoding="utf-8"))["stops"]:
            if "BusStop" in str(st.get("asset", "")):
                out.append((st["asset"], float(st["position"][0]), float(st["position"][1])))
    return out


def shelter_hint(stop, props, near_m=6.0):
    x, y = (float(v) for v in stop["position"][:2])
    best = min(props, key=lambda p: math.hypot(p[1] - x, p[2] - y), default=None)
    if best is not None and math.hypot(best[1] - x, best[2] - y) <= near_m:
        return f"bus shelter {best[0]} on the right curb"
    return "no shelter prop recorded here: stop by distance; the CV detector may still see a shelter"


def build(name, xodr=XODR, route_path=None, props=None):
    from carla_bridge import adapter as A
    from eval import carla_route as CR
    from eval.carla_segment import LEAD_FULL
    rf = route_path or os.path.join(HERE, name + ".json")
    d = json.load(open(rf, encoding="utf-8"))
    pts_xy, stops_cfg, _ = CR.load_ppt(rf)
    order = CR.stop_order(rf)
    pts, n_lead = CR.loop_points(pts_xy, 1, LEAD_FULL)
    route = A.RouteFrame(pts)
    s_pt0 = float(route.s[n_lead])                       # full-lap route s of route point 0 (the start stop)
    stop_s = [(k, v - s_pt0) for k, v in CR.stop_route_s(route, stops_cfg, 1, n_lead, order)]
    turns = CR.route_turns(route)
    lcs = CR.route_lane_changes(route, turns)
    lc_nav = CR.lc_nav_hints(lcs, turns)
    P0 = np.asarray(d["points"], float)
    lap0 = float(np.sum(np.hypot(*np.diff(P0, axis=0).T)))
    wrapped = []                                         # R34: a change announced before the start stop belongs to
    for a, b, kind, off in lc_nav:                       #   the lap end (last leg), unless it is already there
        if a - s_pt0 < 0.0:
            a, b = a + lap0, b + lap0
            if any(abs(a - a2) < 10.0 for a2, _, _, _ in lc_nav):
                continue
        wrapped.append((a, b, kind, off))
    lc_nav = wrapped
    P = np.asarray(d["points"], float)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    jp = junction_passes(P, s, junction_roads(xodr))
    lap = float(s[-1])
    props = shelter_props() if props is None else props
    stops = [dict(id=k, s_m=_r(v), side="right", shelter=shelter_hint(stops_cfg[k], props)) for k, v in stop_s]
    legs, lo = [], -1e9
    for k, v in stop_s:
        hi = v if k != order[-1] else lap + 1.0
        legs.append(dict(to=k,
                         junctions=[dict(cmd=p["cmd"], s_in_m=_r(p["s_in"]), s_out_m=_r(p["s_out"]))
                                    for p in jp if lo <= 0.5 * (p["s_in"] + p["s_out"]) < hi],
                         lane_changes=[dict(side=kind, s_m=_r(a - s_pt0), len_m=_r(max(b - a, ROUND_M)), offset_m=round(abs(off), 1))
                                       for a, b, kind, off in lc_nav if lo <= a - s_pt0 < hi]))
        lo = hi
    return dict(route=name, version=1, lap_m=_r(lap), start=order[-1], stops=stops, legs=legs), jp, turns


def dumps(lab, src_sha=None, src=None, xodr_name="Town10HD.xodr"):
    from road_vision.nav.route_label import flow, _fmt
    L = [f"# {'routes/' if src is None else ''}{lab['route']}.yaml - route label for nav_hints=False (R33). Generated offline by",
         "# carla_bridge/make_route_labels.py from " + (src or "carla_bridge/" + lab["route"] + ".json") + " + " + xodr_name
         + " (map used only to author).",
         "# Runtime knowledge = this file + odometry: stop order and approximate distances, and per leg the intersections",
         "# in order with L/S/R and lane-change intents. Distances: route metres from the start stop, rounded to 5 m;",
         "# intersection s_in/s_out only bound the window in which a camera-detected intersection may take its command.",
         "# Do not edit by hand; regenerate."]
    if src_sha:
        L.append(f"# source route json sha256 {src_sha}")
    L += [f"route: {lab['route']}", f"version: {lab['version']}", f"lap_m: {lab['lap_m']}", f"start: {lab['start']}", "stops:"]
    L += [f"  - {flow(s)}" for s in lab["stops"]]
    L.append("legs:")
    for g in lab["legs"]:
        L.append(f"  - to: {_fmt(g['to'])}")
        for key in ("junctions", "lane_changes"):
            if g[key]:
                L.append(f"    {key}:")
                L += [f"      - {flow(x)}" for x in g[key]]
            else:
                L.append(f"    {key}: []")
    return "\n".join(L) + "\n"


def main():
    import hashlib
    ap = argparse.ArgumentParser()
    ap.add_argument("--xodr", default=XODR)
    ap.add_argument("--out", default=os.path.join(ROOT, "routes"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from road_vision.nav import route_label as RL
    for name in ("route_ppt", "route9"):
        lab, jp, turns = build(name, a.xodr)
        sha = hashlib.sha256(open(os.path.join(HERE, name + ".json"), "rb").read()).hexdigest()[:16]
        txt = dumps(lab, sha)
        assert RL.loads(txt) == lab, "yaml round trip"
        RL.check(lab)
        p = os.path.join(a.out, name + ".yaml")
        open(p, "w", encoding="utf-8").write(txt)
        n_turn = sum(1 for g in lab["legs"] for j in g["junctions"] if j["cmd"] != "S")
        print(f"{p}: {len(lab['stops'])} stops, {sum(len(g['junctions']) for g in lab['legs'])} intersections "
              f"({n_turn} turns; route_turns has {len(turns)}), {sum(len(g['lane_changes']) for g in lab['legs'])} lane changes")


if __name__ == "__main__":
    main()
