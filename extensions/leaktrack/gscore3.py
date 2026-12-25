"""Score of the third 72-qubit test (gtest3/*.npz): the final version against the earlier version and Google's five decoders, on the same shots.
The earlier version was scored on shots 25000..34999 (gtest/) and 35000..49999 (gfresh/). gscore3.py [out.json]"""
import sys; sa=sys.argv; sys.argv=['x']; import os; os.environ.setdefault('SIDE','1')
import json,numpy as np; from ev72 import *; from gscore import cmpr
C=json.load(open('FROZEN_google3.json')); LO,N=C['test_from'],C['test_shots']; RS=C['rounds']; P='d5_at_q5_5'; A=25000; B=35000
def eps(F):
    r=np.array(RS,float); p=np.array([x.mean() for x in F]); n=len(F[0]); F=1-2*p; w=F**2*n/(4*p*(1-p)); y=np.log(F); X=np.stack([np.ones_like(r),r],1); c=np.linalg.solve(X.T@(w[:,None]*X),X.T@(w*y)); return (1-np.exp(c[1]))/2
res=dict(shots=[LO,LO+N],rounds=RS,groups={})
for S in ('sample_11','sample_07'):
    F={}
    for b in 'XZ':
        old={k:(np.load(f'gtest/{S}_{P}_{b}_{k}.npz'),np.load(f'gfresh/{S}_{P}_{b}_{k}.npz')) for k in ('leak_ev','blind_ev')}; on=np.load(f'gfresh/{S}_{P}_{b}_leak_on3.npz')
        for r in RS:
            O=shots(S,P,b,r,LO,LO+N)[1]
            for k,d in DECS.items(): F[k,b,r]=pred(S,P,b,r,d,LO,LO+N)!=O
            for k in ('offline','online'): F[k,b,r]=(np.load(f'gtest3/{S}_{b}_{k}_r{r}.npz')['llr']>0)!=O
            for k,(u,v) in old.items(): F['earlier' if k=='leak_ev' else 'no tracking',b,r]=(np.concatenate([u[f'llr{r}'][:B-A],v[f'llr{r}']])>0)!=O
            F['earlier online, second half',b,r]=(on[f'llr{r}']>0)!=O[B-A:]; F['online, second half',b,r]=F['online',b,r][B-A:]
    ks=list(dict.fromkeys(k for k,_,_ in F)); al=lambda k:np.concatenate([F[k,b,r] for b in 'XZ' for r in RS]); T={k:int(al(k).sum()) for k in ks}; best=min(DECS,key=lambda k:T[k])
    o=dict(n=len(al('offline')),failures=T,best_google=best,eps={k:round(float(np.mean([eps([F[k,b,r] for r in RS]) for b in 'XZ'])),6) for k in ks},per_round={k:[int(sum(F[k,b,r].sum() for b in 'XZ')) for r in RS] for k in ks},per_basis={k:{b:int(sum(F[k,b,r].sum() for r in RS)) for b in 'XZ'} for k in ks},paired={})
    for a,c in (('offline','earlier'),('offline','no tracking'),('offline',best),('online',best),('online','offline'),('online, second half','earlier online, second half')): o['paired'][f'{a} vs {c}']=cmpr(al(a),al(c))
    res['groups'][S]=o; print('\n',S,'shots',o['n'],'best Google',best)
    for k in ks: print('  %-30s %6d  eps %.5f  %s'%(k,T[k],o['eps'][k],' '.join(map(str,o['per_round'][k]))))
    for k,v in o['paired'].items(): print('  ',k,v)
json.dump(res,open(sa[1] if len(sa)>1 else 'google72_test3_d5.json','w'),indent=1)
