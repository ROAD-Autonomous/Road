"""Rebuild the loop so it follows a hand-drawn yellow line (tools/user_route_sketch.png, screenshot of the aerial map).
Steps: yellow pixels -> aerial px (affine found by SIFT matching, tools/scr2aerial.npy) -> CARLA metres (x=(px-644)/4.8, y=(py-454)/4.8);
lane pieces near the line get weight 1, others weight W_OFF; Dijkstra (lane graph, right-hand traffic) between the stops in the given order.
Usage: LOOP_ORDER=5,0,4,1,7,8,6,2,3 python tools/build_yellow.py Town10HD.xodr   Output: tools/loop.json"""
import sys, os, json, math, re
import numpy as np, cv2
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'build_route.py'), encoding='utf-8').read()
prefix = src[:src.index('STOPS = [(28.4')]
sys.argv = [sys.argv[0]] + sys.argv[1:2]
ns = {'__file__': os.path.join(HERE, 'build_route.py'), '__name__': 'br'}
exec(compile(prefix, 'prefix', 'exec'), ns)
P, project, cut, arclen = (ns[k] for k in ('P', 'project', 'cut', 'arclen'))
W_OFF, NEAR, FRAC = 15.0, 5.0, 0.7
im = cv2.cvtColor(cv2.imread(os.path.join(HERE, 'user_route_sketch.png')), cv2.COLOR_BGR2RGB).astype(int)
mask = (im[..., 0] > 220) & (im[..., 1] > 200) & (im[..., 2] < 90)
ys, xs = np.nonzero(mask); M = np.load(os.path.join(HERE, 'scr2aerial.npy'))
ap = np.c_[xs, ys] @ M[:, :2].T + M[:, 2]; yel = np.c_[(ap[:, 0]-644)/4.8, (ap[:, 1]-454)/4.8][::2]
tree = cKDTree(yel)
W = {}
for i, pc in enumerate(P):
    s = arclen(pc['pts']); t = np.arange(0, s[-1]+1e-6, 2.0); q = np.c_[np.interp(t, s, pc['pts'][:, 0]), np.interp(t, s, pc['pts'][:, 1])]
    W[i] = 1.0 if float((tree.query(q)[0] < NEAR).mean()) >= FRAC else W_OFF
W = {i: (2.0 if W[i] > 1 and any(W[j] == 1.0 for j in ns['nb'][i]) else W[i]) for i in W}  # same-direction neighbour lane of a drawn lane is cheap too
ns['W'] = W
lsrc = re.search(r'def leg\(A, B\):.*?return np\.vstack\(parts\), chain', src, re.S).group(0)
lsrc = lsrc.replace("dist = {start: rem}", "dist = {start: rem*W[ia]}").replace("rem+PEN", "rem*W[ia]+PEN").replace("c = (pb[3] if v==ib else P[v]['length'])", "c = (pb[3] if v==ib else P[v]['length'])*W[v]")
exec(lsrc, ns); leg = ns['leg']
OBS = [(-40.9,104.5,357),(54.3,-69.0,270),(-103.5,47.4,0),(12.6,28.9,92),(-7.1,71.7,89),(58.3,129.4,273),(28.4,13.3,None),(-113.8,87.3,None),(109.5,55.0,None)]
order = [int(v) for v in os.environ['LOOP_ORDER'].split(',')]
def snap(x, y, comp):
    d = None if comp is None else np.array([math.sin(math.radians(comp)), -math.cos(math.radians(comp))]); best = None
    for i, pc in enumerate(P):
        if pc['junction'] != '-1': continue
        pr = project(pc['pts'], np.array([x, y])); k = pr[1]; a, b = pc['pts'][k], pc['pts'][k+1]; t = (b-a)/max(np.hypot(*(b-a)), 1e-9)
        if d is not None and float(np.dot(t, d)) < math.cos(math.radians(45)): continue
        if best is None or pr[0] < best[0]: best = (pr[0], i, pr)
    return best
anchors = [(lambda b: (b[1], b[2]))(snap(*OBS[o])) for o in order]
legs = []; used_off = 0
for k in range(len(anchors)):
    pts, chain = leg(anchors[k], anchors[(k+1) % len(anchors)]); legs.append(pts); used_off += sum(P[v]['length'] for v, m in chain if W[v] > 1)
    print('leg', k+1, '->', (k+1) % len(anchors)+1, 'len %.0f m' % arclen(pts)[-1])
pts = np.vstack([legs[0]] + [l[1:] if np.hypot(*(l[0]-pr[-1])) < .6 else l for pr, l in zip(legs, legs[1:])])
if np.hypot(*(pts[0]-pts[-1])) < .6: pts = pts[:-1]
def rs(p, ds):
    q = np.vstack([p, p[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; k = np.r_[True, np.diff(s) > 1e-6]; q, s = q[k], s[k]
    n = int(round(s[-1]/ds)); t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], s[-1]
r, _ = rs(pts, .25); r = np.c_[gaussian_filter1d(r[:, 0], 6, mode='wrap'), gaussian_filter1d(r[:, 1], 6, mode='wrap')]
first = np.array(OBS[order[0]][:2]); r = np.roll(r, -int(np.argmin(np.hypot(*(r-first).T))), axis=0)
out, Ltot = rs(r, 1.0); out = np.vstack([out, out[:1]])
d_to_yellow = tree.query(out)[0]
print('length %.0f m; route points farther than 6 m from the yellow line: %.1f%%; off-sketch lane metres used: %.0f' % (Ltot, 100*float((d_to_yellow > 6).mean()), used_off))
print('stop-to-route', [round(float(np.hypot(*(out-np.array(OBS[o][:2])).T).min()), 1) for o in order])
json.dump({'order': order, 'obs': OBS, 'points': [[round(float(x), 2), round(float(y), 2)] for x, y in out], 'length_m': round(Ltot), 'coverage': None}, open(os.path.join(HERE, 'loop.json'), 'w'), separators=(',', ':'))
