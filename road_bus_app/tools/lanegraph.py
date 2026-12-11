"""Lane-level graph from Town10HD.xodr. Output coords: CARLA world (x, y_carla = -y_xodr)."""
import sys, math, heapq, xml.etree.ElementTree as ET, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from xodr_roads import sample_geom

def poly(e, ds):
    return float(e.get('a'))+float(e.get('b'))*ds+float(e.get('c'))*ds**2+float(e.get('d'))*ds**3

def width_at(lane, ds):
    w = [e for e in lane.findall('width') if float(e.get('sOffset')) <= ds+1e-9]
    return poly(w[-1], ds-float(w[-1].get('sOffset'))) if w else 0.0

def lane_pieces(path, types=('driving',)):
    pieces = []
    for r in ET.parse(path).getroot().iter('road'):
        S=[];X=[];Y=[];H=[]
        for g in r.find('planView'):
            s,x,y,h = sample_geom(g, 0.5); S+=list(s);X+=list(x);Y+=list(y);H+=list(h)
        S,X,Y,H = map(np.array,(S,X,Y,H))
        o = np.argsort(S, kind='stable'); S,X,Y,H = S[o],X[o],Y[o],H[o]
        keep = np.r_[True, np.diff(S) > 1e-6]; S,X,Y,H = S[keep],X[keep],Y[keep],H[keep]
        lanes = r.find('lanes'); offs = lanes.findall('laneOffset')
        secs = lanes.findall('laneSection'); secs_s = [float(z.get('s')) for z in secs]
        Lr = float(r.get('length'))
        for k, sec in enumerate(secs):
            s0 = secs_s[k]; s1 = secs_s[k+1] if k+1 < len(secs) else Lr+1e-6
            idx = np.where((S >= s0-1e-6) & (S <= s1+1e-6))[0]
            if len(idx) < 2: continue
            for side, sign in (('left', 1), ('right', -1)):
                el = sec.find(side)
                if el is None: continue
                lanes_side = sorted(el.findall('lane'), key=lambda l: abs(int(l.get('id'))))
                for li, ln in enumerate(lanes_side):
                    if ln.get('type') not in types: continue
                    pts = []
                    for i in idx:
                        s = S[i]; ds = s - s0
                        oo = [e for e in offs if float(e.get('s')) <= s+1e-9]
                        off = poly(oo[-1], s-float(oo[-1].get('s'))) if oo else 0.0
                        inner = sum(width_at(l2, ds) for l2 in lanes_side[:li])
                        t = off + sign*(inner + width_at(ln, ds)/2)
                        nx, ny = -math.sin(H[i]), math.cos(H[i])
                        pts.append((X[i]+t*nx, -(Y[i]+t*ny)))  # CARLA y
                    pts = np.array(pts)
                    if sign > 0: pts = pts[::-1]  # left lanes drive against s (RHT)
                    seg = np.hypot(*np.diff(pts, axis=0).T)
                    if seg.sum() < 0.05: continue
                    pieces.append(dict(road=r.get('id'), junction=r.get('junction'), section=k,
                                       lane=int(ln.get('id')), pts=pts, length=float(seg.sum())))
    return pieces

def heading(a, b):
    return math.atan2(b[1]-a[1], b[0]-a[0])

def build_graph(pieces, tol=0.6, ang=math.radians(35)):
    starts = np.array([p['pts'][0] for p in pieces]); out = {i: [] for i in range(len(pieces))}
    for i, p in enumerate(pieces):
        e = p['pts'][-1]; he = heading(p['pts'][-2], p['pts'][-1])
        d = np.hypot(*(starts - e).T)
        for j in np.where(d < tol)[0]:
            if j == i: continue
            q = pieces[j]['pts']; hs = heading(q[0], q[1])
            if abs((hs-he+math.pi) % (2*math.pi) - math.pi) < ang:
                out[i].append(j)
    return out

def project(pts, p):
    best = None; acc = 0.0
    for k in range(len(pts)-1):
        a, b = pts[k], pts[k+1]; d = b-a; L = math.hypot(*d)
        t = 0 if L < 1e-9 else max(0, min(1, ((p[0]-a[0])*d[0]+(p[1]-a[1])*d[1])/L**2))
        q = a + t*d; dist = math.hypot(p[0]-q[0], p[1]-q[1])
        if best is None or dist < best[0]: best = (dist, k, t, acc + t*L, q)
        acc += L
    return best

def nearest_piece(pieces, p, exclude_junction=True):
    c = []
    for i, pc in enumerate(pieces):
        if exclude_junction and pc['junction'] != '-1': continue
        pr = project(pc['pts'], p); c.append((pr[0], i, pr))
    c.sort(); return c

def cut(pts, k, t, from_start):
    a, b = pts[k], pts[k+1]; q = a + t*(b-a)
    return np.vstack([q, pts[k+1:]]) if from_start else np.vstack([pts[:k+1], q])

def leg(pieces, graph, A, B):
    """A,B = (piece_index, proj). Dijkstra on pieces; cost = remaining len of A + full intermediates + head of B."""
    ia, pa = A; ib, pb = B
    if ia == ib and pb[3] > pa[3]:
        return np.vstack([cut(pieces[ia]['pts'], pa[1], pa[2], True)[:1], pieces[ia]['pts'][pa[1]+1:pb[1]+1], pb[4][None]]), [ia]
    start_cost = pieces[ia]['length'] - pa[3]
    dist = {ia: start_cost}; prev = {}; h = [(start_cost, ia)]; done = set()
    while h:
        d, u = heapq.heappop(h)
        if u in done: continue
        done.add(u)
        if u == ib and u != ia: break
        for v in graph[u]:
            nd = d + (pb[3] if v == ib else pieces[v]['length'])
            if v not in dist or nd < dist[v] - 1e-9:
                dist[v] = nd; prev[v] = u; heapq.heappush(h, (nd, v))
    if ib not in prev: raise RuntimeError('no path')
    chain = [ib]
    while chain[-1] != ia: chain.append(prev[chain[-1]])
    chain = chain[::-1]
    parts = [cut(pieces[ia]['pts'], pa[1], pa[2], True)]
    for c in chain[1:-1]: parts.append(pieces[c]['pts'])
    parts.append(cut(pieces[ib]['pts'], pb[1], pb[2], False))
    return np.vstack(parts), chain
