"""Score of the one-time test of FROZEN_syc2.json.   syc_score2.py FROZEN_syc2.json out.json
Reads stest2/{free,lm,ln}/{fold}_{patch}_{basis}_offline_r{round}.npz, one log odds per shot."""
import sys,os,json; A=sys.argv[1:]; sys.argv=['x']; J=json.load(open(A[0])); import sycpipe,syc,numpy as np; from scipy.stats import binomtest
C=J['clip']; RS=list(syc.RSY); FO=('syc_even','syc_odd'); LO,HI=J.get('range',[25000,50000]); T=J.get('folder','stest2')
PUB={'d3':{'AlphaQubit, labels':2.901,'dMLE, Cao et al.':2.908,'tensor network':3.028},'d5':{'AlphaQubit, labels':2.748,'tensor network':2.915}}
def one(k,S,p,b,r):
    z=np.load(f'{T}/{k}/{S}_{p}_{b}_offline_r{r}.npz'); assert int(z['first'])==LO and len(z['llr'])==HI-LO and np.isfinite(z['llr']).all(); return z['llr'].astype(float)
def fails(k,S,p,b,r):
    O=syc.data(S.replace('syc_',''),p,b,r,LO,HI)[1]
    if k in ('tn','bm'): return sycpipe.pred(S,p,b,r,dict(tn='tensor_network_contraction',bm='belief_matching')[k],LO,HI).astype(bool)!=O
    if k=='labels': return (np.clip(one('lm',S,p,b,r),-C,C)+np.clip(one('ln',S,p,b,r),-C,C)>0)!=O
    return (one(k,S,p,b,r)>0)!=O
res={}; KS=('labels','free','lm','ln','tn','bm')
for g in ('d3','d5'):
    PS=syc.PATCHES3 if g=='d3' else [syc.PATCH5]; runs=[(S,p,b) for S in FO for p in PS for b in 'XZ']; F={k:{x:{r:fails(k,*x,r) for r in RS} for x in runs} for k in KS}; n=HI-LO
    L=lambda e:100*float(np.mean([syc.ler(e[x],n,RS) for x in runs])); tot={k:int(sum(v.sum() for x in F[k].values() for v in x.values())) for k in KS}
    M={k:{x:[F[k][x][r].mean() for r in RS] for x in runs} for k in KS}; o=dict(published=PUB[g],failures=tot,error_per_round_percent={k:round(L(M[k]),4) for k in KS},interval95={},paired={},per_patch={k:{p+'_'+b:round(100*float(np.mean([syc.ler(M[k][S,p,b],n,RS) for S in FO])),4) for p in PS for b in 'XZ'} for k in KS},per_round={k:{r:int(sum(F[k][x][r].sum() for x in runs)) for r in RS} for k in KS})
    for a in ('labels','free'):    # bootstrap of the shots, every run and round on its own
        rng=np.random.default_rng(0); B=[L({x:rng.binomial(n,M[a][x])/n for x in runs}) for _ in range(1000)]; o['interval95'][a]=[round(float(v),4) for v in np.quantile(B,[.025,.975])]
    f={k:np.concatenate([F[k][x][r] for x in runs for r in RS]) for k in KS}
    for a,b in (('labels','tn'),('free','tn'),('labels','free')): u=int((f[a]&~f[b]).sum()); w=int((f[b]&~f[a]).sum()); o['paired'][f'{a} vs {b}']=dict(change=round(tot[a]/tot[b]-1,4),only_first=u,only_second=w,p=float(binomtest(u,u+w,.5).pvalue))
    res[g]=o; print(g,'published',PUB[g])
    for k in KS: print('  %-7s failures %7d  %.4f %%  %s'%(k,tot[k],o['error_per_round_percent'][k],o['interval95'].get(k,'')))
    for k,v in o['paired'].items(): print('  ',k,v)
json.dump(res,open(A[1],'w'),indent=1)
