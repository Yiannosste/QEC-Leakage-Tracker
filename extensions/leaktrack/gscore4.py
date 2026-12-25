"""Scores of the version with found error groups on the 72-qubit chip (FROZEN_google4.json). gscore4.py fresh|used [out.json]
fresh: the 7 and 19 round files of sample_07, 50 000 shots each, that no version of my decoder had seen (g4test/, g4old/)
used: shots 35000..49999 of sample_11 at 5 to 50 rounds, on which earlier versions have been scored (g4used/, gtest3/, gfresh/)"""
import sys; sa=sys.argv; sys.argv=['x']; import os; os.environ.setdefault('SIDE','1')
import json,numpy as np; from ev72 import *; from gscore import cmpr
C=json.load(open('FROZEN_google4.json')); P='d5_at_q5_5'; part=sa[1]; J=C['runs'][part]; RS=[int(r) for r in J['shots']]
G=dict(DECS); G['cm_corr']='correlated_matching_decoder_with_prior_from_detector_correlations'
def eps(F):
    r=np.array(RS,float); p=np.array([x.mean() for x in F]); n=np.array([len(x) for x in F]); F=1-2*p; w=F**2*n/(4*p*(1-p)); y=np.log(F); X=np.stack([np.ones_like(r),r],1); c=np.linalg.solve(X.T@(w[:,None]*X),X.T@(w*y)); return (1-np.exp(c[1]))/2
res=dict(part=part,settings='FROZEN_google4.json',shots=J['shots'],rounds=RS,groups={})
for S in [J['sample']]:
    F={}
    for b in 'XZ':
        for r in RS:
            lo,hi=J['shots'][str(r)]; O=shots(S,P,b,r,lo,hi)[1]
            for k,d in G.items(): F[k,b,r]=pred(S,P,b,r,d,lo,hi)!=O
            ld=lambda f:(np.load(f)['llr']>0)!=O
            if part=='fresh':
                F['found groups, offline',b,r]=ld(f'g4test/{S}_{P}_{b}_offline_r{r}.npz'); F['found groups, online',b,r]=ld(f'g4test/{S}_{P}_{b}_online_r{r}.npz')
                for k,n in (('v3','without found groups'),('earlier','earlier version'),('notrack','no tracking')): F[n,b,r]=ld(f'g4old/{b}_{k}_r{r}.npz')
            else:
                F['found groups, offline',b,r]=ld(f'g4used/{S}_{P}_{b}_offline_r{r}.npz'); F['without found groups',b,r]=(np.load(f'gtest3/{S}_{b}_offline_r{r}.npz')['llr'][lo-25000:hi-25000]>0)!=O
                for k,n in (('leak_ev','earlier version'),('blind_ev','no tracking')): F[n,b,r]=(np.load(f'gfresh/{S}_{P}_{b}_{k}.npz')[f'llr{r}']>0)!=O
    ks=list(dict.fromkeys(k for k,_,_ in F)); al=lambda k:np.concatenate([F[k,b,r] for b in 'XZ' for r in RS]); T={k:int(al(k).sum()) for k in ks}; best=min(G,key=lambda k:T[k]); me='found groups, offline'
    o=dict(n=len(al(me)),failures=T,best_google=best,eps={k:round(float(np.mean([eps([F[k,b,r] for r in RS]) for b in 'XZ'])),6) for k in ks} if len(RS)>2 else None,per_round={k:[int(sum(F[k,b,r].sum() for b in 'XZ')) for r in RS] for k in ks},per_basis={k:{b:int(sum(F[k,b,r].sum() for r in RS)) for b in 'XZ'} for k in ks},paired={})
    for a,c in [(me,x) for x in ('without found groups','earlier version','no tracking',best)]+([('found groups, online',me),('found groups, online',best)] if part=='fresh' else []): o['paired'][f'{a} vs {c}']=cmpr(al(a),al(c))
    res['groups'][S]=o; print('\n',S,'shots',o['n'],'best Google',best)
    for k in ks: print('  %-26s %6d  %s  %s'%(k,T[k],'eps %.5f'%o['eps'][k] if o['eps'] else '',' '.join(map(str,o['per_round'][k]))))
    for k,v in o['paired'].items(): print('  ',k,v)
json.dump(res,open(sa[2] if len(sa)>2 else f'google72_test4_{part}_d5.json','w'),indent=1)
