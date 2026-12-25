"""Does the noise repeat a fixed pattern over the rounds? Raw detections, no model. For every pair of detectors of one round: is the rate the same in every round, apart from a slow trend?
roundpat.py osc_X.pkl osc_Z.pkl [out.json]"""
import sys,pickle,json,numpy as np; from scipy.stats import chi2 as X2, spearmanr
A=[a for a in sys.argv[1:] if a[:5]!='only=']; only=[int(a[5:]) for a in sys.argv if a[:5]=='only=']; H={b:{r:x for r,x in pickle.load(open(f,'rb')).items() if not only or r in only} for b,f in zip('XZ',A[:2])}
def series(h,u,v,runs=None):
    S={}
    for r,x in h.items():
        if runs and r not in runs: continue
        q=[i for i,(a,b) in enumerate(x['near']) if {x['keys'][a],x['keys'][b]}=={u,v}]
        if not q: return None
        for t in range(1,r): S.setdefault(t,[]).append((x['V'][t-1,q[0]],x['W'][t-1,q[0]]))
    t=np.array(sorted(S)); w=np.array([sum(1/a[1] for a in S[k]) for k in t]); y=np.array([sum(a[0]/a[1] for a in S[k]) for k in t])/w; return t,y,w
def rest(t,y,w,lo=5):
    g=t>=lo; t,y,w=t[g],y[g],w[g]; B=np.vander((t-t.mean())/20,3); s=np.sqrt(w); q=np.linalg.lstsq(B*s[:,None],y*s,rcond=None)[0]; return t,(y-B@q),w,(B@q).mean()
R=[]; h=H['X'][max(H['X'])]; L=sorted(H['X']); half=(set(L[1::2]),set(L[::2]))      # two halves of the runs, to ask if the pattern repeats
for a,b in h['near']:
    u,v=h['keys'][a],h['keys'][b]; o={}
    for x in 'XZ':
        s=series(H[x],u,v)
        if s is None: break
        t,e,w,m=rest(*s); c=float((w*e*e).sum()); n=len(t)-3; o[x]=(c,n,float(X2.sf(c,n)),m,float(np.sqrt(max(0,(e*e).mean()-(1/w).mean()))),e)
        if len(L)<2: o[x]+=(np.nan,); continue
        p,q=[rest(*series(H[x],u,v,k)) for k in half]; k=np.intersect1d(p[0],q[0]); f=lambda z:np.array([z[1][list(z[0]).index(j)] for j in k]); o[x]+=(float(np.corrcoef(f(p),f(q))[0,1]),)
    if len(o)<2: continue
    R.append((u,v,o))
n=len(R); lim=1e-6; S={x:[r for r in R if r[2][x][2]<lim] for x in 'XZ'}; B=[r for r in R if all(r[2][x][2]<lim for x in 'XZ')]
print(n,'pairs | not flat (p < 1e-6): X %d, Z %d, both %d'%(len(S['X']),len(S['Z']),len(B)))
J={'pairs':n,'not flat X':len(S['X']),'not flat Z':len(S['Z']),'both':len(B),'run lengths':L}
if B:
    cc=np.array([np.corrcoef(r[2]['X'][5],r[2]['Z'][5])[0,1] for r in B]); hc=[r[2][x][6] for r in B for x in 'XZ' if r[2][x][6]==r[2][x][6]]
    print('pattern of the X runs against the Z runs, correlation over the rounds: median %.2f, 10 to 90 %% %.2f to %.2f'%(np.median(cc),*np.percentile(cc,[10,90]))); J['X-Z correlation of the pattern, median, 10 and 90 %']=[float(np.median(cc)),*map(float,np.percentile(cc,[10,90]))]
    if hc: print('pattern in one half of the runs against the other half: median %.2f'%np.median(hc)); J['halves of the runs, median correlation']=float(np.median(hc))
    B.sort(key=lambda r:-min(r[2][x][4] for x in 'XZ')); J['pairs with a pattern']=[]
    for u,v,o in B:
        c=float(np.corrcoef(o['X'][5],o['Z'][5])[0,1]); J['pairs with a pattern'].append(dict(pair=[list(map(int,u)),list(map(int,v))],rate={x:round(o[x][3],5) for x in 'XZ'},swing={x:round(o[x][4],5) for x in 'XZ'},chi2={x:round(o[x][0],1) for x in 'XZ'},dof=o['X'][1],xz=round(c,2)))
        if len(J['pairs with a pattern'])<=45: print('%s-%s rate %.2f/%.2f %% swing (sd over the rounds) %.2f/%.2f %% chi2 %.0f/%.0f of %d | halves %.2f/%.2f | X-Z %.2f'%(tuple(int(a) for a in u),tuple(int(a) for a in v),100*o['X'][3],100*o['Z'][3],100*o['X'][4],100*o['Z'][4],o['X'][0],o['Z'][0],o['X'][1],o['X'][6],o['Z'][6],c))
if len(A)>2: json.dump(J,open(A[2],'w'),indent=1)
