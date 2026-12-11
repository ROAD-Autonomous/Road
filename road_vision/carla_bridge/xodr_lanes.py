"""R34: driving-lane centrelines + lane graph from an OpenDRIVE file (authoring only: route generator, offline labels).
Vendored from road_bus_app/tools/{xodr_roads,lanegraph}.py, plus spiral / paramPoly3 / poly3-free sampling for other
towns. Output coords: route-json / CARLA world frame (x, y_carla = -y_xodr). Never imported by road_vision/."""
import math
import xml.etree.ElementTree as ET
import numpy as np


def sample_geom(g, ds=0.5):
    s0, x0, y0, h0, L = (float(g.get(k)) for k in ("s", "x", "y", "hdg", "length"))
    c = list(g)[0]
    n = max(2, int(L / ds) + 1); ss = np.linspace(0, L, n)
    if c.tag == "line":
        return s0 + ss, x0 + ss * np.cos(h0), y0 + ss * np.sin(h0), h0 + 0 * ss
    if c.tag in ("arc", "spiral"):
        k0 = k1 = float(c.get("curvature")) if c.tag == "arc" else None
        if c.tag == "spiral":
            k0, k1 = float(c.get("curvStart")), float(c.get("curvEnd"))
        fine = np.linspace(0, L, max(20, int(L / 0.05)))
        h = h0 + k0 * fine + (k1 - k0) / (2 * L) * fine ** 2
        dx, dy, d = np.cos(h), np.sin(h), np.diff(fine)
        X = x0 + np.r_[0, np.cumsum((dx[:-1] + dx[1:]) / 2 * d)]
        Y = y0 + np.r_[0, np.cumsum((dy[:-1] + dy[1:]) / 2 * d)]
        return s0 + ss, np.interp(ss, fine, X), np.interp(ss, fine, Y), np.interp(ss, fine, h)
    if c.tag == "paramPoly3":
        p = {k: float(c.get(k)) for k in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")}
        t = ss / L if c.get("pRange", "normalized") == "normalized" else ss
        u = p["aU"] + p["bU"] * t + p["cU"] * t ** 2 + p["dU"] * t ** 3
        v = p["aV"] + p["bV"] * t + p["cV"] * t ** 2 + p["dV"] * t ** 3
        du = p["bU"] + 2 * p["cU"] * t + 3 * p["dU"] * t ** 2
        dv = p["bV"] + 2 * p["cV"] * t + 3 * p["dV"] * t ** 2
        return s0 + ss, x0 + u * np.cos(h0) - v * np.sin(h0), y0 + u * np.sin(h0) + v * np.cos(h0), h0 + np.arctan2(dv, du)
    raise ValueError(f"unsupported OpenDRIVE geometry {c.tag}")


def poly(e, ds):
    return float(e.get("a")) + float(e.get("b")) * ds + float(e.get("c")) * ds ** 2 + float(e.get("d")) * ds ** 3


def width_at(lane, ds):
    w = [e for e in lane.findall("width") if float(e.get("sOffset")) <= ds + 1e-9]
    return poly(w[-1], ds - float(w[-1].get("sOffset"))) if w else 0.0


def lane_pieces(path, types=("driving",)):
    """[dict(road, junction, section, lane, pts N x 2 in travel order (right-hand traffic), length, curb)] where
    curb = no driving lane further right in this section (the bus-stop lane)."""
    pieces = []
    for r in ET.parse(path).getroot().iter("road"):
        S, X, Y, H = [], [], [], []
        for g in r.find("planView"):
            s, x, y, h = sample_geom(g, 0.5); S += list(s); X += list(x); Y += list(y); H += list(h)
        S, X, Y, H = map(np.array, (S, X, Y, H))
        o = np.argsort(S, kind="stable"); S, X, Y, H = S[o], X[o], Y[o], H[o]
        keep = np.r_[True, np.diff(S) > 1e-6]; S, X, Y, H = S[keep], X[keep], Y[keep], H[keep]
        lanes = r.find("lanes"); offs = lanes.findall("laneOffset")
        secs = lanes.findall("laneSection"); secs_s = [float(z.get("s")) for z in secs]
        Lr = float(r.get("length"))
        for k, sec in enumerate(secs):
            s0 = secs_s[k]; s1 = secs_s[k + 1] if k + 1 < len(secs) else Lr + 1e-6
            idx = np.where((S >= s0 - 1e-6) & (S <= s1 + 1e-6))[0]
            if len(idx) < 2:
                continue
            for side, sign in (("left", 1), ("right", -1)):
                el = sec.find(side)
                if el is None:
                    continue
                lanes_side = sorted(el.findall("lane"), key=lambda l: abs(int(l.get("id"))))
                drv = [abs(int(l.get("id"))) for l in lanes_side if l.get("type") in types]
                for li, ln in enumerate(lanes_side):
                    if ln.get("type") not in types:
                        continue
                    pts = []
                    for i in idx:
                        s = S[i]; ds = s - s0
                        oo = [e for e in offs if float(e.get("s")) <= s + 1e-9]
                        off = poly(oo[-1], s - float(oo[-1].get("s"))) if oo else 0.0
                        inner = sum(width_at(l2, ds) for l2 in lanes_side[:li])
                        t = off + sign * (inner + width_at(ln, ds) / 2)
                        pts.append((X[i] - t * math.sin(H[i]), -(Y[i] + t * math.cos(H[i]))))
                    pts = np.array(pts)
                    if sign > 0:
                        pts = pts[::-1]                          # left lanes drive against s (RHT)
                    seg = np.hypot(*np.diff(pts, axis=0).T)
                    if seg.sum() < 0.05:
                        continue
                    pieces.append(dict(road=r.get("id"), junction=r.get("junction"), section=k, lane=int(ln.get("id")),
                                       pts=pts, length=float(seg.sum()), curb=abs(int(ln.get("id"))) == max(drv),
                                       width=float(width_at(ln, 0.0))))
    return pieces


def heading(a, b):
    return math.atan2(b[1] - a[1], b[0] - a[0])


def build_graph(pieces, tol=0.6, ang=math.radians(35)):
    """piece i -> successors j (end of i meets start of j, headings within ang)."""
    starts = np.array([p["pts"][0] for p in pieces]); out = {i: [] for i in range(len(pieces))}
    for i, p in enumerate(pieces):
        e = p["pts"][-1]; he = heading(p["pts"][-2], p["pts"][-1])
        for j in np.where(np.hypot(*(starts - e).T) < tol)[0]:
            if j != i:
                q = pieces[j]["pts"]
                if abs((heading(q[0], q[1]) - he + math.pi) % (2 * math.pi) - math.pi) < ang:
                    out[i].append(int(j))
    return out


def lateral_neighbours(pieces):
    """Same road / section / direction, adjacent lane id, same sampling -> lane-change partners."""
    nb = {i: [] for i in range(len(pieces))}
    for i, p in enumerate(pieces):
        for j, q in enumerate(pieces):
            if i != j and p["road"] == q["road"] and p["section"] == q["section"] and p["junction"] == "-1" \
               and (p["lane"] > 0) == (q["lane"] > 0) and abs(abs(p["lane"]) - abs(q["lane"])) == 1 \
               and len(p["pts"]) == len(q["pts"]):
                nb[i].append(j)
    return nb


def project(pts, p):
    """-> (dist, segment k, t, arc length along pts, point)."""
    d = np.diff(pts, axis=0); L2 = np.maximum((d ** 2).sum(1), 1e-12)
    t = np.clip(((p[0] - pts[:-1, 0]) * d[:, 0] + (p[1] - pts[:-1, 1]) * d[:, 1]) / L2, 0, 1)
    q = pts[:-1] + t[:, None] * d
    dist = np.hypot(q[:, 0] - p[0], q[:, 1] - p[1]); k = int(np.argmin(dist))
    acc = np.r_[0, np.cumsum(np.sqrt(L2))]
    return float(dist[k]), k, float(t[k]), float(acc[k] + t[k] * math.sqrt(L2[k])), q[k]
