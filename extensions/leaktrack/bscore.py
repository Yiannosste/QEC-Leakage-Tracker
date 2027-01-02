"""Score of the one-time ibm_boston test (btest/*.npz, written by btest.py): leak tracking against the same decoder without it on the same shots, and against the published BeliefMatching counts (all 4096 shots of the same settings, not paired).
bscore.py [folder] [out.json]"""
import sys,os,json,re,numpy as np; from scipy.stats import binomtest
FD=sys.argv[1] if len(sys.argv)>1 else 'btest'; OUT=sys.argv[2] if len(sys.argv)>2 else 'boston_test.json'; RT=[4,6,8,12,16,20,30]; ST={'Z':('0','1'),'X':('plus','minus')}
def pair(a,b): x=int((a&~b).sum()); y=int((b&~a).sum()); return dict(ours=int(a.sum()),theirs=int(b.sum()),change=round(float(a.sum()/b.sum()-1),4),only_ours=x,only_theirs=y,p=float(binomtest(x,x+y,.5).pvalue))
def boot(a,b,g,n=2000):
    """95 % interval of the change, resampling the runs (patch, basis), which are the independent pieces"""
    rng=np.random.default_rng(0); k=np.unique(g); A=np.array([a[g==i].sum() for i in k]); B=np.array([b[g==i].sum() for i in k]); r=[]
    for _ in range(n): j=rng.integers(0,len(k),len(k)); r.append(A[j].sum()/B[j].sum()-1)
    return [round(float(v),4) for v in np.quantile(r,[.025,.975])]
res={}
for D in ('d3','d5'):
    F={'leak':[],'blind':[]}; G=[]; R=[]; pub=np.zeros(2); per={}; names=sorted({'_'.join(f.split('_')[:2]) for f in os.listdir(FD) if f.startswith(D+'_')}); i=0; miss=[]
    for p in names:
        for b in 'XZ':
            fs=[f'{FD}/{p}_{b}_{m}.npz' for m in ('leak','blind')]
            if not all(os.path.exists(f) for f in fs): miss.append(f'{p}_{b}'); continue
            z=[np.load(f) for f in fs]; n0=[]
            for s in ST[b]:
                for r in RT:
                    O=z[0][f'lab_{s}_{r}'].astype(bool); assert (O==z[1][f'lab_{s}_{r}'].astype(bool)).all(); a=[(q[f'llr_{s}_{r}']>0)!=O for q in z]; F['leak'].append(a[0]); F['blind'].append(a[1]); G.append(np.full(len(O),i)); R.append(np.full(len(O),r)); P=z[0][f'pub_{s}_{r}']; pub+=[P[0],P[2]]; n0.append([a[0].sum(),a[1].sum(),len(O),P[0],P[2]])
            t=np.array(n0).sum(0); per[f'{p}_{b}']=dict(leak=int(t[0]),blind=int(t[1]),shots=int(t[2]),rate_leak=round(t[0]/t[2],4),rate_blind=round(t[1]/t[2],4),rate_published=round(t[3]/t[4],4)); i+=1
    if not G: continue
    a,c,g,rr=np.concatenate(F['leak']),np.concatenate(F['blind']),np.concatenate(G),np.concatenate(R); o=dict(runs=i,missing=miss,shots=len(a),rate=dict(leak=round(float(a.mean()),4),blind=round(float(c.mean()),4),published=round(float(pub[0]/pub[1]),4)),leak_vs_blind=dict(pair(a,c),ci=boot(a,c,g)),per_round={int(r):[int(a[rr==r].sum()),int(c[rr==r].sum()),int((rr==r).sum())] for r in RT},runs_where_tracking_wins=int(sum(v['leak']<v['blind'] for v in per.values())),runs_where_tracking_loses=int(sum(v['leak']>v['blind'] for v in per.values())),per_run=per); res[D]=o
    print(D,{k:v for k,v in o.items() if k!='per_run'})
json.dump(res,open(OUT,'w'),indent=1)
