"""R34-7 GT (offline, scoring only): intersection type + open branches per junction pass of a route, from the
OpenDRIVE lane graph (carla_bridge/xodr_lanes.py). For a pass (make_route_labels.junction_passes) the approach is
the route point 3 m before s_in; the approach lanes = driving pieces of that road in the travel direction ending
within 15 m of it; open branches = the junction pieces they continue into, each classed by its heading change
(|dh| < 30 deg = S, CARLA frame: left decreases the heading). Type: LSR cross, LS T_left, SR T_right, LR T_stem,
single L / R = curve, S only = none; >= 5 approach roads into the junction = plaza."""
import math
import numpy as np

TYPES = ("none", "curve", "T_left", "T_right", "T_stem", "cross", "plaza")


def wrapd(a):
    return (a + 180.0) % 360.0 - 180.0


def cmd_of(dh):
    return "S" if abs(dh) < 30 else ("L" if dh < 0 else "R")


def piece_turn(p):
    q = p["pts"]; k = min(3, len(q) - 1)
    h0 = math.degrees(math.atan2(q[k][1] - q[0][1], q[k][0] - q[0][0]))
    h1 = math.degrees(math.atan2(q[-1][1] - q[-1 - k][1], q[-1][0] - q[-1 - k][0]))
    return wrapd(h1 - h0)


def type_of(opts, n_app=0):
    if n_app >= 5:
        return "plaza"
    o = "".join(c for c in "LSR" if c in opts)
    return {"LSR": "cross", "LS": "T_left", "SR": "T_right", "LR": "T_stem", "L": "curve", "R": "curve"}.get(o, "none")


class JunctionGT:
    def __init__(self, net):
        self.net = net
        P, G = net.P, net.G
        self.app = {}                                      # junction id -> set of approach roads
        for i, p in enumerate(P):
            if p["junction"] == "-1":
                for j in G[i]:
                    if P[j]["junction"] != "-1":
                        self.app.setdefault(P[j]["junction"], set()).add(p["road"])

    def branches(self, x, y, hdg_deg):
        """Approach point (route json frame) + travel heading -> (open set 'LSR' subset, junction id, n approaches)."""
        P, G = self.net.P, self.net.G
        best = None
        for i, p in enumerate(P):
            if p["junction"] != "-1" or not any(P[j]["junction"] != "-1" for j in G[i]):
                continue
            e = p["pts"][-1]
            d = math.hypot(e[0] - x, e[1] - y)
            if d > 15.0:
                continue
            q = p["pts"]; h = math.degrees(math.atan2(q[-1][1] - q[-2][1], q[-1][0] - q[-2][0]))
            if abs(wrapd(h - hdg_deg)) > 35:
                continue
            if best is None or d < best[0]:
                best = (d, i)
        if best is None:
            return None, None, 0
        p0 = P[best[1]]
        lanes = [i for i, p in enumerate(P) if p["road"] == p0["road"] and p["section"] == p0["section"]
                 and (p["lane"] > 0) == (p0["lane"] > 0)]
        js = [j for i in lanes for j in G[i] if P[j]["junction"] != "-1"]
        if not js:
            return None, None, 0
        jid = P[js[0]]["junction"]
        return {cmd_of(piece_turn(P[j])) for j in js}, jid, len(self.app.get(jid, ()))


def route_passes(net, route_json, xodr):
    """[(s_in, s_out, cmd, type, opts, jid)] along a route json (label frame s from point 0)."""
    import json
    from carla_bridge import make_route_labels as M
    d = json.load(open(route_json, encoding="utf-8"))
    Pp = np.asarray(d["points"], float); s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(Pp, axis=0).T))]
    hd = np.degrees(np.arctan2(np.gradient(Pp[:, 1]), np.gradient(Pp[:, 0])))
    gt = JunctionGT(net); out = []
    for jp in M.junction_passes(Pp, s, M.junction_roads(xodr)):
        sa = jp["s_in"] - 3.0
        i = int(np.searchsorted(s, sa)) % len(Pp)
        opts, jid, n = gt.branches(Pp[i, 0], Pp[i, 1], hd[i])
        if opts is None:
            out.append((jp["s_in"], jp["s_out"], jp["cmd"], None, None, jp["j"])); continue
        opts = set(opts) | {jp["cmd"]}                       # the route's own move is open by construction
        out.append((jp["s_in"], jp["s_out"], jp["cmd"], type_of(opts, n), "".join(c for c in "LSR" if c in opts), jp["j"]))
    return out
