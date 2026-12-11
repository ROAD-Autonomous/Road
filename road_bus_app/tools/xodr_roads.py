import xml.etree.ElementTree as ET, numpy as np
def sample_geom(g, ds=0.5):
    s0=float(g.get('s'));x0=float(g.get('x'));y0=float(g.get('y'));h0=float(g.get('hdg'));L=float(g.get('length'))
    c=list(g)[0]; n=max(2,int(L/ds)+1); ss=np.linspace(0,L,n)
    if c.tag=='line':
        return s0+ss, x0+ss*np.cos(h0), y0+ss*np.sin(h0), h0+0*ss
    if c.tag in('arc','spiral'):
        if c.tag=='arc': k0=k1=float(c.get('curvature'))
        else: k0=float(c.get('curvStart'));k1=float(c.get('curvEnd'))
        fine=np.linspace(0,L,max(20,int(L/0.05)))
        h=h0+k0*fine+(k1-k0)/(2*L)*fine**2
        dx=np.cos(h);dy=np.sin(h); d=np.diff(fine)
        X=x0+np.r_[0,np.cumsum((dx[:-1]+dx[1:])/2*d)];Y=y0+np.r_[0,np.cumsum((dy[:-1]+dy[1:])/2*d)]
        return s0+ss,np.interp(ss,fine,X),np.interp(ss,fine,Y),np.interp(ss,fine,h)
    if c.tag=='paramPoly3':
        p={k:float(c.get(k)) for k in ['aU','bU','cU','dU','aV','bV','cV','dV']}
        norm=c.get('pRange','normalized')=='normalized'
        t=ss/L if norm else ss
        u=p['aU']+p['bU']*t+p['cU']*t**2+p['dU']*t**3; v=p['aV']+p['bV']*t+p['cV']*t**2+p['dV']*t**3
        du=p['bU']+2*p['cU']*t+3*p['dU']*t**2; dv=p['bV']+2*p['cV']*t+3*p['dV']*t**2
        X=x0+u*np.cos(h0)-v*np.sin(h0);Y=y0+u*np.sin(h0)+v*np.cos(h0)
        return s0+ss,X,Y,h0+np.arctan2(dv,du)
    raise ValueError(c.tag)
def poly(e,ds):
    return float(e.get('a'))+float(e.get('b'))*ds+float(e.get('c'))*ds**2+float(e.get('d'))*ds**3
def roads(path):
    out=[]
    for r in ET.parse(path).getroot().iter('road'):
        S=[];X=[];Y=[];H=[]
        for g in r.find('planView'):
            s,x,y,h=sample_geom(g);S+=list(s);X+=list(x);Y+=list(y);H+=list(h)
        S,X,Y,H=map(np.array,(S,X,Y,H))
        lanes=r.find('lanes'); offs=lanes.findall('laneOffset')
        secs=lanes.findall('laneSection'); secs_s=[float(z.get('s')) for z in secs]
        left=np.zeros_like(S);right=np.zeros_like(S);off=np.zeros_like(S)
        for i,s in enumerate(S):
            o=[e for e in offs if float(e.get('s'))<=s+1e-9]; off[i]=poly(o[-1],s-float(o[-1].get('s'))) if o else 0
            k=max(j for j,ss in enumerate(secs_s) if ss<=s+1e-9) if any(ss<=s+1e-9 for ss in secs_s) else 0
            sec=secs[k]; ds=s-secs_s[k]
            for side,arr in (('left',left),('right',right)):
                el=sec.find(side)
                if el is None: continue
                tot=0
                for ln in el.findall('lane'):
                    if ln.get('type') in ('driving','parking','bidirectional','stop','shoulder','biking','border','none','median'):
                        w=[e for e in ln.findall('width') if float(e.get('sOffset'))<=ds+1e-9]
                        if w and ln.get('type') in('driving','parking','bidirectional','stop','shoulder','biking'):
                            tot+=poly(w[-1],ds-float(w[-1].get('sOffset')))
                arr[i]=tot
        nx=-np.sin(H);ny=np.cos(H)
        cx=X+off*nx;cy=Y+off*ny
        out.append(dict(id=r.get('id'),junction=r.get('junction'),
            center=np.c_[X,Y],L=np.c_[cx+left*nx,cy+left*ny],R=np.c_[cx-right*nx,cy-right*ny]))
    return out
