"""Rebuild the ROAD Town10 reference route from Town10HD.xodr driving-lane centerlines.

Usage: python tools/build_route.py path/to/Town10HD.xodr
Writes tools/route_points.json and tests/fixtures/town10_lane_centerlines.json (CARLA world x, y; y = -xodr y).
Route: Dijkstra over lane pieces (right-hand traffic), lane changes blended with smoothstep,
then a 1.5 m Gaussian smooth and 1 m resampling. Not a replacement for checking a real CARLA drive.
"""
import sys, os, json, heapq, math
import numpy as np
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lanegraph import lane_pieces, build_graph, nearest_piece, cut, project, heading
XODR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'Town10HD.xodr')
P = lane_pieces(XODR); G = build_graph(P)
nb = {i: [] for i in range(len(P))}
for i,p in enumerate(P):
    for j,q in enumerate(P):
        if i!=j and p['road']==q['road'] and p['section']==q['section'] and p['junction']=='-1' \
           and (p['lane']>0)==(q['lane']>0) and abs(abs(p['lane'])-abs(q['lane']))==1 and len(p['pts'])==len(q['pts']):
            nb[i].append(j)
PEN = 8.0
def arclen(p): return np.r_[0, np.cumsum(np.hypot(*np.diff(p,axis=0).T))]
def blend(src, dst, s0, length):
    s = arclen(dst); w = np.clip((s-s0)/max(length,1e-6), 0, 1); w = w*w*(3-2*w)
    return (1-w)[:,None]*src + w[:,None]*dst

def leg(A, B):
    ia, pa = A; ib, pb = B
    start = (ia, 'start')
    rem = P[ia]['length']-pa[3]
    dist = {start: rem}; prev = {}; h=[(rem, 0, start)]; cnt=1
    for x in nb[ia]:
        if rem > 8: k=(x,('sb',ia)); dist[k]=rem+PEN; prev[k]=start; h.append((dist[k],cnt,k)); cnt+=1
    heapq.heapify(h); done=set(); goal=None
    while h:
        d,_,st = heapq.heappop(h)
        if st in done: continue
        done.add(st); u = st[0]
        if u==ib and st!=start and not (st[1]!='start' and isinstance(st[1],tuple) and st[1][0]=='sb' and ia==ib): goal=st; break
        for w in G[u]:
            for v,mode in [(w,'f')]+[(x,('b',w)) for x in nb[w]]:
                if v==ib and mode!='f' and pb[3] < 12: continue
                c = (pb[3] if v==ib else P[v]['length']) + (PEN if mode!='f' else 0)
                k=(v,mode); nd=d+c
                if k not in dist or nd < dist[k]-1e-9:
                    dist[k]=nd; prev[k]=st; heapq.heappush(h,(nd,cnt,k)); cnt+=1
    chain=[goal]
    while chain[-1]!=start: chain.append(prev[chain[-1]])
    chain=chain[::-1]
    parts=[]
    for n,(v,mode) in enumerate(chain):
        pts = P[v]['pts']; last = n==len(chain)-1
        if mode=='start':
            if len(chain)>1 and chain[1][1][0]=='sb': continue
            pts = cut(pts, pa[1], pa[2], True)
        elif mode[0]=='sb':
            s0 = pa[3]; avail = P[v]['length']-s0
            pts = blend(P[mode[1]]['pts'], pts, s0, min(25, 0.8*avail))
            pts = cut(pts, pa[1], pa[2], True); pts[0] = pa[4]
        elif mode[0]=='b':
            avail = pb[3] if v==ib and last else P[v]['length']
            pts = blend(P[mode[1]]['pts'], pts, 0, min(30, 0.8*avail))
        if v==ib and last:
            pts = cut(pts, pb[1], pb[2], False); pts[-1] = pb[4]
        if parts and np.hypot(*(pts[0]-parts[-1][-1])) < 0.6: pts = pts[1:]
        parts.append(pts)
    return np.vstack(parts), chain


STOPS = [(28.4,13.3),(-113.8,87.3),(57.3,141.2),(109.5,55.0)]
anch = [(i,pr) for d,i,pr in (nearest_piece(P,s)[0] for s in STOPS)]
legs = []; road_seq = []  # non-junction roads in travel order, with the lane start point (orientation)
for k in range(4):
    pts, chain = leg(anch[k], anch[(k+1)%4]); legs.append(pts)
    for v, m in chain:
        if P[v]['junction'] == '-1' and (not road_seq or road_seq[-1][0] != P[v]['road']):
            road_seq.append([P[v]['road'], [round(float(c), 2) for c in P[v]['pts'][0]]])
    print(k+1, '->', (k+1)%4+1, 'len %.1f m' % arclen(pts)[-1])
pts = np.vstack([legs[0]] + [l[1:] if np.hypot(*(l[0]-prev[-1]))<0.6 else l for prev,l in zip(legs, legs[1:])])
if np.hypot(*(pts[0]-pts[-1])) < 0.6: pts = pts[:-1]
def resample_closed(p, ds):
    q = np.vstack([p, p[:1]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q,axis=0).T))]
    n = int(round(s[-1]/ds)); t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, q[:,0]), np.interp(t, s, q[:,1])], s[-1]
r, L = resample_closed(pts, 0.25)
r = np.c_[gaussian_filter1d(r[:,0], 6, mode='wrap'), gaussian_filter1d(r[:,1], 6, mode='wrap')]  # sigma 1.5 m
STOPS = [(28.4,13.3),(-113.8,87.3),(57.3,141.2),(109.5,55.0)]
# rotate so the loop starts at the point nearest stop 1
i0 = int(np.argmin(np.hypot(*(r-np.array(STOPS[0])).T))); r = np.roll(r, -i0, axis=0)
out, L = resample_closed(r, 1.0)
out = np.vstack([out, out[:1]])
print('points', len(out), 'length %.1f m' % L)
dev = np.array([min(project(p['pts'], q)[0] for p in P) for q in out])
print('max dev from any driving-lane centerline %.2f m, p95 %.2f' % (dev.max(), np.percentile(dev,95)))
for s in STOPS: print(s, 'nearest route pt %.2f m' % np.hypot(*(out-np.array(s)).T).min())
step = np.hypot(*np.diff(out,axis=0).T); print('step min/max %.2f %.2f' % (step.min(), step.max()))
h = np.unwrap(np.arctan2(*np.diff(out,axis=0).T[::-1])); print('max heading change per m %.1f deg' % np.degrees(np.abs(np.diff(h))).max())
json.dump([[round(float(x),2), round(float(y),2)] for x,y in out], open(os.path.join(HERE,'route_points.json'),'w'), separators=(',',':'))

os.makedirs(os.path.join(HERE,'..','tests','fixtures'), exist_ok=True)
json.dump([[[round(float(x),2),round(float(y),2)] for x,y in p['pts'][::2].tolist()+[p['pts'][-1].tolist()]] for p in P],
          open(os.path.join(HERE,'..','tests','fixtures','town10_lane_centerlines.json'),'w'), separators=(',',':'))

if road_seq[0][0] == road_seq[-1][0]: road_seq = road_seq[:-1]
json.dump(road_seq, open(os.path.join(HERE, 'route_roads.json'), 'w'))
print('road sequence', [r for r, _ in road_seq])
