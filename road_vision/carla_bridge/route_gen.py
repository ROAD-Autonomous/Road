"""R34 item 5 (P0P1): random valid bus loops with stops, authored offline from a town's OpenDRIVE (the map is used ONLY
here and in make_route_labels). Output = the 534d0c5 formats: <name>.json (route json like carla_bridge/route9.json,
plus a static.prop.busstop placement per stop) and <name>.yaml (route label, carla_bridge/make_route_labels.py).
  python -m carla_bridge.route_gen --xodr PATH | --town Town10HD --carla_root DIR | --from_carla 127.0.0.1:2000
                                   [--seed 1] [--n 1] [--stops 6-9] [--out routes/gen]
Validity (else resample): 6-9 stops, each on a straight curb-lane stretch (rightmost driving lane, heading spread
< STRAIGHT_DEG over +-15 m, >= JUNC_CLEAR_M from any junction road), same-direction stops >= MIN_GAP_M apart; every leg routable on
the lane graph (successor links + lane changes on >= 20 m pieces); legs 50-900 m, lap 600-4000 m; no lane piece used
twice and no same-direction self-overlap (one projection per place); no U-turn (|turn| > 150 deg)."""
import argparse, hashlib, heapq, json, math, os
import numpy as np

from carla_bridge import xodr_lanes as XL

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STRAIGHT_DEG, JUNC_CLEAR_M, MIN_GAP_M = 3.0, 15.0, 50.0
LEG_MIN, LEG_MAX, LAP_MIN, LAP_MAX = 50.0, 900.0, 600.0, 4000.0
LC_PEN, LC_MIN_PIECE = 8.0, 20.0
PROP_BP, PROP_OFF_M = "static.prop.busstop", 1.8


class Net:
    def __init__(self, xodr):
        self.xodr = xodr
        self.sha = hashlib.sha256(open(xodr, "rb").read()).hexdigest()
        self.P = XL.lane_pieces(xodr)
        self.G = XL.build_graph(self.P)
        self.NB = XL.lateral_neighbours(self.P)
        jp = [p["pts"] for p in self.P if p["junction"] != "-1"]
        self.J = np.vstack(jp) if jp else np.zeros((0, 2))


def wrapd(a):
    return (a + 180.0) % 360.0 - 180.0


def arclen(p):
    return np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]


def curb_chains(net):
    """Maximal runs of successor-linked non-junction curb pieces (lane sections split long roads) -> [[piece, ...]]."""
    P, G = net.P, net.G
    ok = {i for i, p in enumerate(P) if p["junction"] == "-1" and p["curb"]}
    nxt = {i: [j for j in G[i] if j in ok] for i in ok}
    has_prev = {j for i in ok for j in nxt[i]}
    chains, seen = [], set()
    for i in sorted(ok - has_prev) + sorted(ok):
        if i in seen:
            continue
        ch = [i]; seen.add(i)
        while len(nxt[ch[-1]]) == 1 and nxt[ch[-1]][0] not in seen:
            ch.append(nxt[ch[-1]][0]); seen.add(ch[-1])
        chains.append(ch)
    return chains


def stop_candidates(net, step=5.0, half=15.0):
    """[(piece, s along the piece, x, y, yaw_deg, lane width)] at the centre of a straight 2*half m curb stretch
    (may span lane sections of one road chain) clear of junction roads by JUNC_CLEAR_M."""
    out = []
    for ch in curb_chains(net):
        pts, owner, off = [], [], []
        for i in ch:
            q = net.P[i]["pts"]
            if pts and np.hypot(*(q[0] - pts[-1][-1])) < 0.6:
                q = q[1:]
            pts.append(q); owner += [i] * len(q)
        pts = np.vstack(pts); owner = np.asarray(owner)
        if len(pts) < 3:
            continue
        s = arclen(pts)
        if s[-1] < 2 * half:
            continue
        h = np.unwrap(np.arctan2(np.gradient(pts[:, 1]), np.gradient(pts[:, 0])))
        for sc in np.arange(half, s[-1] - half + 1e-6, step):
            w = (s >= sc - half) & (s <= sc + half)
            if np.degrees(np.ptp(h[w])) > STRAIGHT_DEG:
                continue
            x, y = np.interp(sc, s, pts[:, 0]), np.interp(sc, s, pts[:, 1])
            if len(net.J) and np.hypot(net.J[:, 0] - x, net.J[:, 1] - y).min() < JUNC_CLEAR_M:
                continue
            i = int(owner[min(int(np.searchsorted(s, sc)), len(s) - 1)])
            s_i = XL.project(net.P[i]["pts"], (x, y))[3]
            if s_i < 1.0 or net.P[i]["length"] - s_i < 1.0:      # keep the stop inside one piece (projection sanity)
                continue
            out.append((i, float(s_i), float(x), float(y), float(np.degrees(np.interp(sc, s, h))), net.P[i]["width"]))
    return out


def blend(src, dst, s0, length):
    s = arclen(dst); w = np.clip((s - s0) / max(length, 1e-6), 0, 1); w = w * w * (3 - 2 * w)
    return (1 - w)[:, None] * src + w[:, None] * dst


def cut(pts, k, t, from_start):
    q = pts[k] + t * (pts[k + 1] - pts[k])
    return np.vstack([q, pts[k + 1:]]) if from_start else np.vstack([pts[:k + 1], q])


def leg(net, A, B):
    """A, B = (piece, projection). -> (points, [(piece, mode)], length) or None. Dijkstra over pieces; a lane change
    (mode = the piece it starts from) costs LC_PEN extra and blends over min(30, 0.8 length) m."""
    P, G, NB = net.P, net.G, net.NB
    ia, pa = A; ib, pb = B
    if ia == ib and pb[3] > pa[3] + 5.0:
        pts = cut(P[ia]["pts"], pa[1], pa[2], True)
        k = max(pb[1] - pa[1], 0)
        pts = np.vstack([pts[:k + 1], pb[4][None]])
        return pts, [(ia, "f")], float(arclen(pts)[-1])
    start = (ia, "f"); rem = P[ia]["length"] - pa[3]
    dist, prev, h, n, done, goal = {start: rem}, {}, [(rem, 0, start)], 1, set(), None
    while h:
        d, _, st = heapq.heappop(h)
        if st in done:
            continue
        done.add(st); u = st[0]
        if u == ib and st != start:
            goal = st; break
        for w in G[u]:
            opts = [(w, "f")] + ([(x, w) for x in NB[w]] if P[w]["length"] >= LC_MIN_PIECE else [])
            for v, mode in opts:
                if v == ib and mode != "f" and pb[3] < 12.0:
                    continue
                c = (pb[3] if v == ib else P[v]["length"]) + (LC_PEN if mode != "f" else 0.0)
                k_ = (v, mode)
                if k_ not in dist or d + c < dist[k_] - 1e-9:
                    dist[k_] = d + c; prev[k_] = st; heapq.heappush(h, (d + c, n, k_)); n += 1
    if goal is None:
        return None
    chain = [goal]
    while chain[-1] != start:
        chain.append(prev[chain[-1]])
    chain = chain[::-1]
    parts = []
    for j, (v, mode) in enumerate(chain):
        pts = P[v]["pts"]; last = j == len(chain) - 1
        if j == 0:
            pts = cut(pts, pa[1], pa[2], True)
        elif mode != "f":
            avail = pb[3] if (v == ib and last) else P[v]["length"]
            pts = blend(P[mode]["pts"], pts, 0.0, min(30.0, 0.8 * avail))
        if v == ib and last:
            pts = cut(pts, pb[1], pb[2], False)
        if parts and np.hypot(*(pts[0] - parts[-1][-1])) < 0.6:
            pts = pts[1:]
        if len(pts):
            parts.append(pts)
    pts = np.vstack(parts)
    return pts, chain, float(arclen(pts)[-1])


def resample_closed(p, ds):
    q = np.vstack([p, p[:1]]); s = arclen(q)
    n = int(round(s[-1] / ds)); t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], float(s[-1])


def gauss_wrap(x, sigma):
    """Circular Gaussian smoothing, numpy only (no scipy needed on the laptop); same kernel as scipy truncate=4."""
    r = int(4.0 * sigma + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    xp = np.r_[x[-r:], x, x[:r]]
    return np.convolve(xp, k, mode="valid")


def smooth_loop(pts, start_xy):
    if np.hypot(*(pts[0] - pts[-1])) < 0.6:
        pts = pts[:-1]
    r, _ = resample_closed(pts, 0.25)
    r = np.c_[gauss_wrap(r[:, 0], 6.0), gauss_wrap(r[:, 1], 6.0)]                                   # sigma 1.5 m
    r = np.roll(r, -int(np.argmin(np.hypot(*(r - np.asarray(start_xy)).T))), axis=0)
    out, L = resample_closed(r, 1.0)
    return np.vstack([out, out[:1]]), L


def self_overlap(pts, near=2.0, gap_s=30.0, ang=45.0):
    s = arclen(pts); h = np.degrees(np.arctan2(np.gradient(pts[:, 1]), np.gradient(pts[:, 0])))
    L = s[-1]
    for i in range(0, len(pts) - 1, 2):
        d = np.hypot(pts[:, 0] - pts[i, 0], pts[:, 1] - pts[i, 1])
        ds = np.abs(s - s[i]); ds = np.minimum(ds, L - ds)
        dh = np.abs((h - h[i] + 180) % 360 - 180)
        if np.any((d < near) & (ds > gap_s) & (dh < ang)):
            return True
    return False


def max_turn_deg(pts, win=15.0):
    s = arclen(pts); h = np.unwrap(np.arctan2(np.gradient(pts[:, 1]), np.gradient(pts[:, 0])))
    k = max(1, int(win))
    return float(np.degrees(np.abs(h[k:] - h[:-k])).max()) if len(h) > k else 0.0


def reach_edges(net):
    """piece -> pieces enterable next (successor, or a lane-change partner of the successor)."""
    if not hasattr(net, "_E"):
        net._E = {u: sorted({w for w in net.G[u]} | {x for w in net.G[u] if net.P[w]["length"] >= LC_MIN_PIECE
                                                       for x in net.NB[w]}) for u in net.G}
    return net._E


def scc_of(net, i):
    """Pieces both reachable from i and reaching back to i (a loop through i can only use these)."""
    E = reach_edges(net)
    R = {u: [] for u in E}
    for u, vs in E.items():
        for v in vs:
            R[v].append(u)
    def bfs(adj):
        seen, st = {i}, [i]
        while st:
            for v in adj[st.pop()]:
                if v not in seen:
                    seen.add(v); st.append(v)
        return seen
    return bfs(E) & bfs(R)


def proj(net, c):
    return c[0], XL.project(net.P[c[0]]["pts"], (c[2], c[3]))


def sample(net, cands, rng, k=None):
    """One random attempt -> (stops [cand], legs) or (None, reason)."""
    k = int(rng.integers(6, 10)) if k is None else k
    idx = rng.permutation(len(cands)); chosen = []
    comp = scc_of(net, cands[idx[0]][0])                  # only stops that a loop through the first one can visit
    for i in idx:
        if cands[i][0] not in comp:
            continue
        c = cands[i]
        if all(math.hypot(c[2] - o[2], c[3] - o[3]) >= MIN_GAP_M or abs(wrapd(c[4] - o[4])) > 90.0 for o in chosen):
            chosen.append(c)
        if len(chosen) == k:
            break
    if len(chosen) < k:
        return None, "not enough spaced candidates"
    tour, rest = [chosen[0]], chosen[1:]                  # greedy nearest-by-route tour from a random first stop
    legs = []
    while rest:
        best = None
        for c in rest:
            r = leg(net, proj(net, tour[-1]), proj(net, c))
            if r is not None and (best is None or r[2] < best[1][2]):
                best = (c, r)
        if best is None:
            return None, "unreachable stop"
        tour.append(best[0]); rest.remove(best[0]); legs.append(best[1])
    back = leg(net, proj(net, tour[-1]), proj(net, tour[0]))
    if back is None:
        return None, "no way back to the start stop"
    legs.append(back)
    return (tour, legs), None


def validate(net, tour, legs):
    lens = [l[2] for l in legs]
    if min(lens) < LEG_MIN or max(lens) > LEG_MAX:
        return None, f"leg length {min(lens):.0f}-{max(lens):.0f} m"
    from collections import Counter
    on_stop = Counter(c[0] for c in tour)                  # a piece holding n stops appears in n + 1 legs (end, start)
    if any(n > 1 + on_stop[p] for p, n in Counter(v for l in legs for v, _ in l[1]).items()):
        return None, "lane piece used twice"
    raw = np.vstack([l[0] if j == 0 else l[0][1:] for j, l in enumerate(legs)])
    pts, lap = smooth_loop(raw, (tour[0][2], tour[0][3]))
    if not LAP_MIN <= lap <= LAP_MAX:
        return None, f"lap {lap:.0f} m"
    if max_turn_deg(pts) > 150.0:
        return None, "U-turn"
    if self_overlap(pts):
        return None, "self-overlap"
    return (pts, lap), None


def generate(net, seed, name, k=None, tries=400):
    rng = np.random.default_rng(seed)
    cands = stop_candidates(net)
    why = {}
    for _ in range(tries):
        res, err = sample(net, cands, rng, k)
        if res is None:
            why[err] = why.get(err, 0) + 1; continue
        ok, err = validate(net, *res)
        if ok is None:
            why[err] = why.get(err, 0) + 1; continue
        tour, legs = res; pts, lap = ok
        return route_json(net, name, seed, tour, pts, lap), dict(tries=sum(why.values()) + 1, rejected=why,
                                                                  candidates=len(cands))
    raise RuntimeError(f"no valid route in {tries} tries (seed {seed}): {why}")


def route_json(net, name, seed, tour, pts, lap):
    stops = []
    for j, (_, _, x, y, yaw, w) in enumerate(tour):
        rx, ry = -math.sin(math.radians(yaw)), math.cos(math.radians(yaw))     # CARLA right of heading yaw
        off = w / 2.0 + PROP_OFF_M
        stops.append(dict(id=f"stop{j + 1}", asset=f"{PROP_BP} (generated, right curb)", position=[round(x, 2), round(y, 2)],
                          prop=dict(blueprint=PROP_BP, x=round(x + off * rx, 2), y=round(y + off * ry, 2), yaw=round(yaw, 1))))
    return dict(source=f"carla_bridge/route_gen.py seed={seed} from {os.path.basename(net.xodr)}", source_sha256=net.sha,
                note="Generated offline (map used only by the generator). Coordinates: CARLA frame (y = -OpenDRIVE y), lane "
                     "centres smoothed 1.5 m. Stop order = visiting order; start at stop1, one lap, stop1 again at the lap end. "
                     "prop = static.prop.busstop spawned by eval/carla_run.py on the right curb (orientation not verified "
                     "in CARLA).",
                name=name, loop=True, lap_m=round(lap, 1),
                points=[[round(float(a), 2), round(float(b), 2)] for a, b in pts], stops=stops,
                stop_order=[f"stop{j + 1}" for j in range(1, len(tour))] + ["stop1"], dwell_s=15)


def write(out_dir, rj, xodr):
    """route json + label yaml next to each other -> (json path, yaml path, label dict)."""
    from carla_bridge import make_route_labels as ML
    from road_vision.nav import route_label as RL
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, rj["name"] + ".json")
    txt = json.dumps(rj, ensure_ascii=False, separators=(",", ":"))
    open(jp, "w", encoding="utf-8").write(txt)
    lab, _, _ = ML.build(rj["name"], xodr, route_path=jp, props=[(PROP_BP, s["position"][0], s["position"][1])
                                                                  for s in rj["stops"]])
    y = ML.dumps(lab, hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16], src=os.path.relpath(jp, ROOT).replace(os.sep, "/"),
                 xodr_name=os.path.basename(xodr))
    assert RL.loads(y) == lab, "yaml round trip"
    RL.check(lab)
    yp = os.path.join(out_dir, rj["name"] + ".yaml")
    open(yp, "w", encoding="utf-8").write(y)
    return jp, yp, lab


def xodr_from_carla(hostport, out_dir):
    """Save the loaded CARLA map's OpenDRIVE to <out_dir>/<Town>.xodr (authoring input only) -> path."""
    import carla
    host, _, port = hostport.partition(":")
    c = carla.Client(host or "127.0.0.1", int(port or 2000)); c.set_timeout(20.0)
    m = c.get_world().get_map()
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, m.name.split("/")[-1].replace("_Opt", "") + ".xodr")
    open(p, "w", encoding="utf-8").write(m.to_opendrive())
    return p


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--xodr", default=None)
    ap.add_argument("--town", default="Town10HD")
    ap.add_argument("--carla_root", default=os.environ.get("CARLA_ROOT"),
                    help="CARLA package root; the xodr is CarlaUE4/Content/Carla/Maps/OpenDrive/<town>.xodr")
    ap.add_argument("--from_carla", default=None, metavar="HOST:PORT",
                    help="take the OpenDRIVE of the map loaded in a running CARLA (world.get_map().to_opendrive())")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=1, help="routes to make (seeds seed .. seed+n-1)")
    ap.add_argument("--stops", type=int, default=None, help="fixed stop count 6-9 (default random)")
    ap.add_argument("--out", default=os.path.join(ROOT, "routes", "gen"))
    a = ap.parse_args(argv)
    xodr = a.xodr
    if xodr is None and a.from_carla:
        xodr = xodr_from_carla(a.from_carla, a.out)
    if xodr is None:
        if not a.carla_root:
            raise SystemExit("--xodr PATH or --carla_root DIR (or CARLA_ROOT) is needed")
        xodr = os.path.join(a.carla_root, "CarlaUE4", "Content", "Carla", "Maps", "OpenDrive", a.town + ".xodr")
    if not os.path.isfile(xodr):
        raise SystemExit(f"OpenDRIVE file not found: {xodr}")
    if a.stops is not None and not 6 <= a.stops <= 9:
        raise SystemExit("--stops must be 6-9")
    net = Net(xodr)
    town = os.path.splitext(os.path.basename(xodr))[0].lower()
    for seed in range(a.seed, a.seed + a.n):
        rj, info = generate(net, seed, f"{town}_gen_s{seed}", a.stops)
        jp, yp, lab = write(a.out, rj, xodr)
        n_j = sum(len(g["junctions"]) for g in lab["legs"])
        cm = "".join(j["cmd"] for g in lab["legs"] for j in g["junctions"])
        print(f"{jp}\n{yp}\n  {len(rj['stops'])} stops, lap {rj['lap_m']:.0f} m, {n_j} intersections ({cm}), "
              f"{sum(len(g['lane_changes']) for g in lab['legs'])} lane changes; tries {info['tries']} "
              f"(rejected {info['rejected']}), {info['candidates']} stop candidates")


if __name__ == "__main__":
    main()
