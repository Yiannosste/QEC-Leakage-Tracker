"""All clocks of the 72-qubit chip in the raw detections: every pair of detectors of one round, X and Z runs together (same period, own phases). clockall.py osc_X.pkl osc_Z.pkl [out.json]"""
import sys,pickle,json,numpy as np
A=sys.argv[1:]; H={b:pickle.load(open(f,'rb')) for b,f in zip('XZ',A[:2])}; fr=np.linspace(1/40,.5,1200)
def series(h,u,v):
    S={}
    for r,x in h.items():
        q=[i for i,(a,b) in enumerate(x['near']) if {x['keys'][a],x['keys'][b]}=={u,v}]
        if not q: return None
        for t in range(1,r): S.setdefault(t,[]).append((x['V'][t-1,q[0]],x['W'][t-1,q[0]]))
    t=np.array(sorted(S)); w=np.array([sum(1/a[1] for a in S[k]) for k in t]); y=np.array([sum(a[0]/a[1] for a in S[k]) for k in t])/w; return t,y,w
def scan(t,y,w,fs):
    """gain in chi2 of a sine with a free phase over a constant, at every frequency"""
    out=[]; y0=(w*y).sum()/w.sum(); s0=(w*(y-y0)**2).sum(); sw=np.sqrt(w)
    for f in fs:
        B=np.stack([np.ones(len(t)),np.cos(2*np.pi*f*t),np.sin(2*np.pi*f*t)],1); q=np.linalg.lstsq(B*sw[:,None],y*sw,rcond=None)[0]; out.append((s0-(w*(y-B@q)**2).sum(),*q))
    return np.array(out),s0
R=[]; h=H['X'][max(H['X'])]
for a,b in h['near']:
    u,v=h['keys'][a],h['keys'][b]; d=[series(H[x],u,v) for x in 'XZ']
    if None in d: continue
    G=[scan(*x,fr) for x in d]; g=G[0][0][:,0]+G[1][0][:,0]; k=int(g.argmax()); f=np.linspace(max(fr[k]-.0012,.02),min(fr[k]+.0012,.5),61); GG=[scan(*x,f) for x in d]; gg=GG[0][0][:,0]+GG[1][0][:,0]; k=int(gg.argmax()); q=[x[0][k] for x in GG]; left=[x[1]-y[0] for x,y in zip(G,q)]
    R.append(dict(pair=[u,v],chi2=float(gg[k]),period=float(1/f[k]),mean=[float(x[1]) for x in q],amplitude=[float(np.hypot(x[2],x[3])) for x in q],phase=[float(np.arctan2(-x[3],x[2])) for x in q],part=[float(x[0]) for x in q],rest=[float(x/(len(d[0][0])-3)) for x in left]))
R.sort(key=lambda x:-x['chi2']); print(len(R),'pairs in both bases'); 
if len(A)>2: json.dump(R,open(A[2],'w'),indent=1)
for x in R[:70]: print('%s-%s chi2 %.0f (%.0f + %.0f) period %.3f mean %.4f/%.4f amplitude %.4f/%.4f phase %+.2f/%+.2f rest %.1f/%.1f'%(tuple(int(a) for a in x['pair'][0]),tuple(int(a) for a in x['pair'][1]),x['chi2'],*x['part'],x['period'],*x['mean'],*x['amplitude'],*x['phase'],*x['rest']))
