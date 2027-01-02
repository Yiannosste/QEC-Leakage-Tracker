"""Score of the Sycamore test halves (stest/*.npz, written once by sycpipe.py) against Google's own predictions for the same shots and the published numbers.
sscore.py [folder] [out.json]      both folds together cover all 50 000 shots of every run"""
import sys,os,json,numpy as np; sys_argv=sys.argv; sys.argv=['x']; from sycpipe import *; from scipy.stats import binomtest; sys.argv=sys_argv
FD=sys.argv[1] if len(sys.argv)>1 else 'stest'; OUT=sys.argv[2] if len(sys.argv)>2 else 'sycamore_test.json'
PUB={'d3':{'tensor network (published)':3.028,'AlphaQubit (published)':2.901,'dMLE, Cao et al. (published)':2.908},'d5':{'tensor network (published)':2.915,'AlphaQubit (published)':2.748}}
OURS={'leak_free':'leak tracking, no labels','blind_free':'without leak tracking, no labels','leak_lab':'leak tracking, labels','blind_lab':'without leak tracking, labels'}
P={'d3':syc.PATCHES3,'d5':[syc.PATCH5]}; FO=('syc_even','syc_odd')
def fails(p,b,k):
    """r -> bool failures over both test halves, or None"""
    out={r:[] for r in RSG}
    for S in FO:
        if k not in DECS:
            f=f'{FD}/{S}_{p}_{b}_{k}.npz'
            if not os.path.exists(f): return None
            z=np.load(f)
        for r in RSG: O=s72.data(S,p,b,r,25000,50000)[1]; out[r].append((pred(S,p,b,r,DECS[k],25000,50000) if k in DECS else z[f'llr{r}']>0)!=O)
    return {r:np.concatenate(v) for r,v in out.items()}
def main():
    res={}
    for g in ('d3','d5'):
        F={}
        for k in list(DECS)+list(OURS):
            v={(p,b):fails(p,b,k) for p in P[g] for b in 'XZ'}
            if all(x is not None for x in v.values()): F[k]=v
        if not any(k in F for k in OURS): continue
        L=lambda v:100*float(np.mean([syc.ler([d[r].mean() for r in RSG],len(d[RSG[0]])) for d in v.values()])); tot={k:int(sum(d[r].sum() for d in v.values() for r in RSG)) for k,v in F.items()}; o=dict(failures=tot,error_per_round_percent={k:round(L(v),4) for k,v in F.items()},per_run={k:{f'{p}_{b}':round(100*syc.ler([d[r].mean() for r in RSG],50000),4) for (p,b),d in v.items()} for k,v in F.items()},per_round={k:{r:int(sum(d[r].sum() for d in v.values())) for r in RSG} for k,v in F.items()},published=PUB[g],paired={},ci={})
        flat={k:np.concatenate([d[r] for d in v.values() for r in RSG]) for k,v in F.items()}
        def pair(a,b): x=int((flat[a]&~flat[b]).sum()); y=int((flat[b]&~flat[a]).sum()); return dict(ours=tot[a],theirs=tot[b],change=round(tot[a]/tot[b]-1,4),only_ours=x,only_theirs=y,p=float(binomtest(x,x+y,.5).pvalue))
        for k in OURS:
            if k in F:
                o['paired'][f'{k} vs tensor network']=pair(k,'tn')
                # bootstrap over shots, every run and round on its own, for the error per round
                rng=np.random.default_rng(0); B=[]
                for _ in range(400): B.append(100*float(np.mean([syc.ler([rng.binomial(len(d[r]),d[r].mean())/len(d[r]) for r in RSG],len(d[RSG[0]])) for d in F[k].values()])))
                o['ci'][k]=[round(float(v),4) for v in np.quantile(B,[.025,.975])]
        for a,b in (('leak_free','blind_free'),('leak_lab','blind_lab'),('leak_lab','leak_free')):
            if a in F and b in F: o['paired'][f'{a} vs {b}']=pair(a,b)
        res[g]=o; print('\n',g,'published',PUB[g])
        for k in F: print('  %-11s failures %7d  error per round %.3f %%  %s'%(k,tot[k],o['error_per_round_percent'][k],o['ci'].get(k,'')))
        for k,v in o['paired'].items(): print('  ',k,v)
    json.dump(res,open(OUT,'w'),indent=1)
if __name__=='__main__': main()
