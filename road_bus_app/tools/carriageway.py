"""Per-road drivable carriageway (driving lanes only) from Town10HD.xodr, CARLA world coords (y = -xodr y).
Returns for each road: midline (centre of the driving lanes) and left/right driving edges, sampled every 0.5 m along s."""
import math, xml.etree.ElementTree as ET, numpy as np
from xodr_roads import sample_geom
from lanegraph import poly, width_at

def carriageways(path):
    out = {}
    for r in ET.parse(path).getroot().iter('road'):
        S=[];X=[];Y=[];H=[]
        for g in r.find('planView'):
            s,x,y,h = sample_geom(g, 0.5); S+=list(s);X+=list(x);Y+=list(y);H+=list(h)
        S,X,Y,H = map(np.array,(S,X,Y,H)); o=np.argsort(S,kind='stable'); S,X,Y,H=S[o],X[o],Y[o],H[o]
        keep=np.r_[True,np.diff(S)>1e-6]; S,X,Y,H=S[keep],X[keep],Y[keep],H[keep]
        lanes=r.find('lanes'); offs=lanes.findall('laneOffset'); secs=lanes.findall('laneSection'); secs_s=[float(z.get('s')) for z in secs]
        lo=np.full(len(S),np.nan); hi=np.full(len(S),np.nan)
        for i,s in enumerate(S):
            k=max([j for j,v in enumerate(secs_s) if v<=s+1e-9] or [0]); sec=secs[k]; ds=s-secs_s[k]
            oo=[e for e in offs if float(e.get('s'))<=s+1e-9]; off=poly(oo[-1],s-float(oo[-1].get('s'))) if oo else 0.0
            ts=[]
            for side,sign in (('left',1),('right',-1)):
                el=sec.find(side)
                if el is None: continue
                acc=0.0
                for ln in sorted(el.findall('lane'),key=lambda l:abs(int(l.get('id')))):
                    w=width_at(ln,ds); a,b=acc,acc+w; acc=b
                    if ln.get('type')=='driving' and w>0.3: ts+= [off+sign*a, off+sign*b]
            if ts: lo[i]=min(ts); hi[i]=max(ts)
        ok=~np.isnan(lo)
        if ok.sum()<2: continue
        S,X,Y,H,lo,hi=S[ok],X[ok],Y[ok],H[ok],lo[ok],hi[ok]
        nx,ny=-np.sin(H),np.cos(H)
        f=lambda t: np.c_[X+t*nx, -(Y+t*ny)]
        out[r.get('id')]=dict(junction=r.get('junction'), mid=f((lo+hi)/2), left=f(hi), right=f(lo), width=hi-lo)
    return out
