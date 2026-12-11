"""Yellow centre lines for display: where a road's section has driving lanes on BOTH sides, the line between them
(reference line + laneOffset). Junction roads are skipped. Output tools/center_lines.json in CARLA x,y (y=-xodr y)."""
import sys, os, json, math, numpy as np, xml.etree.ElementTree as ET
from shapely.geometry import LineString
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from xodr_roads import sample_geom
def poly(e, ds): return float(e.get('a'))+float(e.get('b'))*ds+float(e.get('c'))*ds**2+float(e.get('d'))*ds**3
XODR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'Town10HD.xodr')
lines = []
for r in ET.parse(XODR).getroot().iter('road'):
    if r.get('junction') != '-1': continue
    S=[];X=[];Y=[];H=[]
    for g in r.find('planView'):
        s,x,y,h = sample_geom(g, 0.5); S+=list(s);X+=list(x);Y+=list(y);H+=list(h)
    S,X,Y,H = map(np.array,(S,X,Y,H)); o=np.argsort(S,kind='stable'); S,X,Y,H=S[o],X[o],Y[o],H[o]
    k=np.r_[True,np.diff(S)>1e-6]; S,X,Y,H=S[k],X[k],Y[k],H[k]
    lanes=r.find('lanes'); offs=lanes.findall('laneOffset'); secs=lanes.findall('laneSection'); ss=[float(z.get('s')) for z in secs]
    Lr=float(r.get('length'))
    for k_,sec in enumerate(secs):
        s0=ss[k_]; s1=ss[k_+1] if k_+1<len(secs) else Lr+1e-6
        has=lambda side:(sec.find(side) is not None and any(l.get('type')=='driving' for l in sec.find(side).findall('lane')))
        if not (has('left') and has('right')): continue
        idx=np.where((S>=s0-1e-6)&(S<=s1+1e-6))[0]
        if len(idx)<2: continue
        pts=[]
        for i in idx:
            oo=[e for e in offs if float(e.get('s'))<=S[i]+1e-9]
            t=poly(oo[-1],S[i]-float(oo[-1].get('s'))) if oo else 0.0
            pts.append((X[i]-t*math.sin(H[i]), -(Y[i]+t*math.cos(H[i]))))
        lines.append(pts)
out=[[ [round(x,1),round(y,1)] for x,y in LineString(p).simplify(0.15).coords] for p in lines if LineString(p).length>3]
json.dump(out,open(os.path.join(HERE,'center_lines.json'),'w'),separators=(',',':'))
print(len(out),'lines', sum(len(l) for l in out),'pts')
