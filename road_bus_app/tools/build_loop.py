"""Build the 6-stop endless loop for ROAD from observed CARLA stop locations.
Usage: python tools/build_loop.py [Town10HD.xodr]   (needs numpy, scipy)
Stops are real bus positions read from CARLA HUD (x, y, compass). Snapped to the driving lane whose direction matches.
Loop order and via points are chosen to maximise road coverage within a length cap. Output: tools/loop.json
"""
import sys, os, json, math, itertools, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'build_route.py'), encoding='utf-8').read()
prefix = src[:src.index('STOPS = [(28.4')]
sys.argv = [sys.argv[0]] + sys.argv[1:2]
ns = {'__file__': os.path.join(HERE, 'build_route.py'), '__name__': 'br'}
exec(compile(prefix, 'build_route_prefix', 'exec'), ns)
P, G, leg, arclen, project, nearest_piece, cut, heading = (ns[k] for k in ('P','G','leg','arclen','project','nearest_piece','cut','heading'))
from scipy.ndimage import gaussian_filter1d

# x, y, compass(deg, 0=N=-y, 90=E=+x)  read from the user's CARLA HUD screenshots
OBS = [(-40.9,104.5,357),(54.3,-69.0,270),(-103.5,47.4,0),(12.6,28.9,92),(-7.1,71.7,89),(58.3,129.4,273),(28.4,13.3,None),(-113.8,87.3,None),(109.5,55.0,None)]
CAP = float(os.environ.get('LOOP_CAP', 3600))

def snap(x, y, comp):
    d = None if comp is None else np.array([math.sin(math.radians(comp)), -math.cos(math.radians(comp))])
    best = None
    for i, pc in enumerate(P):
        if pc['junction'] != '-1': continue
        pr = project(pc['pts'], np.array([x, y]))
        k = pr[1]; a, b = pc['pts'][k], pc['pts'][k+1]; t = (b-a)/max(np.hypot(*(b-a)), 1e-9)
        if d is not None and float(np.dot(t, d)) < math.cos(math.radians(45)): continue
        if best is None or pr[0] < best[0]: best = (pr[0], i, pr)
    return best
anchors = []
for n, (x, y, c) in enumerate(OBS):
    dist, i, pr = snap(x, y, c); anchors.append((i, pr))
    print('stop', n, (x, y, c), 'lane offset %.1f m  road %s lane %d' % (dist, P[i]['road'], P[i]['lane']))

# road samples for coverage (every 8 m along every non-junction lane)
S = []
for pc in P:
    if pc['junction'] != '-1': continue
    s = arclen(pc['pts']); n = max(2, int(s[-1] // 8))
    t = np.linspace(0, s[-1], n)
    S += list(zip(np.interp(t, s, pc['pts'][:, 0]), np.interp(t, s, pc['pts'][:, 1])))
S = np.array(S); R = 20.0
def covered(poly):
    q = np.vstack([poly]); out = np.zeros(len(S), bool)
    for k in range(0, len(q), 4):
        out |= np.hypot(*(S - q[k]).T) < R
    return out

cache = {}
def L(a, b):
    k = (a[0], round(a[1][3], 1), b[0], round(b[1][3], 1))
    if k not in cache:
        try:
            pts, ch = leg(a, b); cache[k] = (pts, float(arclen(pts)[-1]), covered(pts))
        except Exception:
            cache[k] = None
    return cache[k]

STOP_PTS = [np.array(a[1][4]) for a in anchors]
def passes_once(legs):
    pts = np.vstack(legs); s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]; tot = s[-1]
    for q in STOP_PTS:
        idx = np.where(np.hypot(*(pts - q).T) < 3.0)[0]
        if len(idx) == 0: continue
        clusters = 1
        for a, b in zip(idx, idx[1:]):
            if s[b] - s[a] > 30: clusters += 1
        if clusters > 1 and (s[idx[0]] + tot - s[idx[-1]]) <= 30: clusters -= 1
        if clusters > 1: return False
    return True
def evaluate(seq):
    tot = 0; cov = np.zeros(len(S), bool); legs = []
    for a, b in zip(seq, seq[1:] + seq[:1]):
        r = L(a, b)
        if r is None: return None
        tot += r[1]; cov |= r[2]; legs.append(r[0])
    if not passes_once(legs): return None
    return tot, cov.mean(), legs
t0 = time.time()
best = None
FIXED = [int(v) for v in os.environ['LOOP_ORDER'].split(',')] if os.environ.get('LOOP_ORDER') else None  # OBS indexes in stop-number order
for perm in ([] if FIXED else itertools.permutations(range(1, len(anchors)))):
    order = [0] + list(perm); e = evaluate([anchors[i] for i in order])
    if e is None: continue
    key = (e[1], -e[0])
    if best is None or key > best[0]: best = (key, order)
order = FIXED if FIXED else best[1]; seq = [anchors[i] for i in order]; names = list(order)
if os.environ.get('FORCE_VIA'):  # 'k:x,y,compass;x,y,compass' = forced via points after the k-th stop (1-based), in order
    k, spec = os.environ['FORCE_VIA'].split(':'); fv = []
    for item in spec.split(';'):
        x, y, cp = [float(v) for v in item.split(',')]; d_, i_, pr_ = snap(x, y, cp); fv.append((i_, pr_)); print('forced via', (x, y, cp), 'lane offset %.1f m' % d_)
    seq = seq[:int(k)] + fv + seq[int(k):]
e = evaluate(seq); print('stop-only order', [o+1 for o in order], 'len %.0f m coverage %.1f%%' % (e[0], 100*e[1]), 'time %.0fs' % (time.time()-t0))

# greedy via points (candidates: middle of each lane piece), keep length <= CAP
cands = []
for i, pc in enumerate(P):
    if pc['junction'] != '-1' or pc['length'] < 20: continue
    mid = pc['pts'][len(pc['pts'])//2]; cands.append((i, project(pc['pts'], mid)))
BOX = [float(v) for v in os.environ['EXCLUDE_VIA_BOX'].split(',')] if os.environ.get('EXCLUDE_VIA_BOX') else None  # xmin,ymin,xmax,ymax: no coverage detours here
if BOX: cands = [cd for cd in cands if not (BOX[0] <= cd[1][4][0] <= BOX[2] and BOX[1] <= cd[1][4][1] <= BOX[3])]
vias = []  # (position in seq after which inserted, anchor)
cur = e
while True:
    bestg = None
    for ci, cand in enumerate(cands):
        for pos in range(len(seq)):
            trial = seq[:pos+1] + [cand] + seq[pos+1:]
            r = evaluate(trial)
            if r is None or r[0] > CAP: continue
            gain = (r[1]-cur[1]) / max(r[0]-cur[0], 1.0)
            if r[1]-cur[1] > 0.004 and (bestg is None or gain > bestg[0]): bestg = (gain, pos, cand, r)
    if bestg is None: break
    _, pos, cand, r = bestg; seq = seq[:pos+1] + [cand] + seq[pos+1:]; cur = r
    print('via added len %.0f m coverage %.1f%%' % (cur[0], 100*cur[1]), 'time %.0fs' % (time.time()-t0))
stop_idx = [seq.index(anchors[o]) if False else None for o in order]
# positions of the six stops inside seq
pos_of = []
for o in order:
    for k, a in enumerate(seq):
        if a is anchors[o]: pos_of.append(k)
legs = cur[2]
pts = np.vstack([legs[0]] + [l[1:] if np.hypot(*(l[0]-pr[-1])) < .6 else l for pr, l in zip(legs, legs[1:])])
if np.hypot(*(pts[0]-pts[-1])) < .6: pts = pts[:-1]
def rs(p, ds):
    q = np.vstack([p, p[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    k = np.r_[True, np.diff(s) > 1e-6]; q, s = q[k], s[k]
    n = int(round(s[-1]/ds)); t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], s[-1]
r, _ = rs(pts, .25)
r = np.c_[gaussian_filter1d(r[:, 0], 6, mode='wrap'), gaussian_filter1d(r[:, 1], 6, mode='wrap')]
first = np.array(OBS[order[0]][:2]); r = np.roll(r, -int(np.argmin(np.hypot(*(r-first).T))), axis=0)
out, Ltot = rs(r, 1.0); out = np.vstack([out, out[:1]])
dev = [float(np.hypot(*(out-np.array(o[:2])).T).min()) for o in OBS]
print('final length %.0f m coverage %.1f%%' % (Ltot, 100*cur[1]), 'stop-to-route dist', [round(d, 1) for d in dev])
json.dump({'order': [o for o in order], 'obs': OBS, 'points': [[round(float(x), 2), round(float(y), 2)] for x, y in out],
           'length_m': round(Ltot), 'coverage': round(float(cur[1]), 3)}, open(os.path.join(HERE, 'loop.json'), 'w'), separators=(',', ':'))
