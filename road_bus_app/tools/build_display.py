"""Display geometry for the ROAD dashboard (needs numpy, scipy, shapely).

Usage: python tools/build_display.py path/to/Town10HD.xodr   (run tools/build_route.py first)
- road_shape.json: union of all driving-lane carriageways, closed (+3/-3 m) then opened (-1.5/+1.5 m) with
  round joins, simplified 0.12 m -> smooth bands and rounded junctions. Sidewalk/parking/shoulder lanes excluded.
- center_route.json: the same road sequence as route_points.json, but along each road's carriageway midline
  (centre of its driving lanes); junctions follow the lane route's arc with a blended sideways offset, 3 m Gaussian smooth,
  1 m spacing. DISPLAY ONLY. ETA/bridge keep the lane-accurate route_points.json.
"""
import sys, os, json, numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from carriageway import carriageways
XODR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'Town10HD.xodr')
C = carriageways(XODR)
STOPS = [(28.4,13.3),(-113.8,87.3),(57.3,141.2),(109.5,55.0)]

# 1) road shape
U = unary_union([p for p in (Polygon(np.vstack([c['left'], c['right'][::-1]])).buffer(0) for c in C.values()) if p.area > 1])
S = U.buffer(3.0, join_style='round', quad_segs=8).buffer(-3.0, join_style='round', quad_segs=8)
S = S.buffer(-1.5, join_style='round', quad_segs=8).buffer(1.5, join_style='round', quad_segs=8).simplify(0.12)
ring = lambda r: [[round(x, 1), round(y, 1)] for x, y in list(r.coords)[:-1]]
shape = [[ring(g.exterior)] + [ring(h) for h in g.interiors if Polygon(h).area > 20]
         for g in (S.geoms if isinstance(S, MultiPolygon) else [S]) if g.area > 50]
json.dump(shape, open(os.path.join(HERE, 'road_shape.json'), 'w'), separators=(',', ':'))

# 2) centred display route
seq = json.load(open(os.path.join(HERE, 'route_roads.json')))
parts = []
for road, start in seq:
    mid = C[road]['mid']
    if np.hypot(*(mid[0]-start)) > np.hypot(*(mid[-1]-start)): mid = mid[::-1]
    parts.append(mid)
# Junction bridges: follow the lane-accurate route's real arc through the junction, shifted sideways by an
# offset that blends (smoothstep along arc length) from road A's midline offset to road B's.
lane = np.array(json.load(open(os.path.join(HERE, 'route_points.json'))))[:-1]
N = len(lane)
def nearest_idx(p, start=None, window=None):
    idx = np.arange(N) if start is None else (start + np.arange(window)) % N
    return int(idx[np.argmin(np.hypot(*(lane[idx]-p).T))])
def bridge(mA, mB, i_from):
    iA = nearest_idx(mA, i_from, 200); iB = nearest_idx(mB, iA, 200)
    idx = (iA + np.arange((iB-iA) % N + 1)) % N
    seg = lane[idx]; s = np.r_[0, np.cumsum(np.hypot(*np.diff(seg, axis=0).T))]
    w = (s/max(s[-1], 1e-6))[:, None]; w = w*w*(3-2*w)
    oA, oB = mA-lane[iA], mB-lane[iB]
    return seg + (1-w)*oA + w*oB, iB
loop = []; cursor = nearest_idx(parts[0][0])
for i, m in enumerate(parts):
    nxt = parts[(i+1) % len(parts)]; loop.append(m)
    b, cursor = bridge(m[-1], nxt[0], nearest_idx(m[-1], cursor, 300))
    loop.append(b[1:-1])
def resample_closed(p, ds):
    q = np.vstack([p, p[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    k = np.r_[True, np.diff(s) > 1e-6]; q, s = q[k], s[k]
    t = np.linspace(0, s[-1], int(round(s[-1]/ds)), endpoint=False)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], s[-1]
r, _ = resample_closed(np.vstack(loop), .25)
r = np.c_[gaussian_filter1d(r[:, 0], 12, mode='wrap'), gaussian_filter1d(r[:, 1], 12, mode='wrap')]
r = np.roll(r, -int(np.argmin(np.hypot(*(r-np.array(STOPS[0])).T))), axis=0)
out, L = resample_closed(r, 1.0); out = np.vstack([out, out[:1]])
json.dump([[round(float(x), 2), round(float(y), 2)] for x, y in out], open(os.path.join(HERE, 'center_route.json'), 'w'), separators=(',', ':'))
os.makedirs(os.path.join(HERE, '..', 'tests', 'fixtures'), exist_ok=True)
json.dump([[[round(float(x), 2), round(float(y), 2)] for x, y in C[rd]['mid'][::2]] for rd, _ in seq],
          open(os.path.join(HERE, '..', 'tests', 'fixtures', 'town10_route_road_midlines.json'), 'w'), separators=(',', ':'))
print('shape parts', len(shape), 'centre route', len(out), 'pts, %.1f m' % L)
for s in STOPS: print(s, 'offset from centre route %.2f m' % np.hypot(*(out-np.array(s)).T).min())
