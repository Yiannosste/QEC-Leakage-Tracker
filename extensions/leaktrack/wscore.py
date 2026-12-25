"""Score of the one-time Willow test (wtest/*.npz, written by wilpipe.py) against the decoder outputs Google published for the same shots (correlated matching, Harmony, Libra, all with the RL prior).
wscore.py d3|d5|d7 [folder] [out.json]      only complete (all patches of that distance, both bases) round counts are used"""
import sys,os,json,numpy as np; A=sys.argv; sys.argv=['x']; from wilpipe import *; from gscore import cmpr
P={'d3':['d3_at_q10_7','d3_at_q2_7','d3_at_q4_5','d3_at_q4_9','d3_at_q6_11','d3_at_q6_3','d3_at_q6_7','d3_at_q8_5','d3_at_q8_9'],'d5':['d5_at_q4_7','d5_at_q6_5','d5_at_q6_9','d5_at_q8_7'],'d7':['d7_at_q6_7']}
G=A[1]; FD=A[2] if len(A)>2 else 'wtest'; OUT=A[3] if len(A)>3 else f'willow_test_{G}.json'; CF=json.load(open('FROZEN_wil.json')); LO,N=CF['test_from'],CF['test_shots']; DE=ev72.DECS; OURS=[k for k in ('leak','blind')]
ps=[p for p in P[G] if any(f.startswith(f'wil_{p}_') for f in os.listdir(FD))]; res={'shots per run':N,'patches':ps,'rounds':{}}; F={}
for r in CF['test_rounds']:
    have=[k for k in OURS if all(os.path.exists(f'{FD}/wil_{p}_{b}_{k}_r{r}.npz') for p in ps for b in 'XZ')]
    if not have: continue
    for p in ps:
        for b in 'XZ':
            O=g72.shots('wil',p,b,r,LO,LO+N)[1]
            for k in have: F[k,p,b,r]=(np.load(f'{FD}/wil_{p}_{b}_{k}_r{r}.npz')['llr']>0)!=O
            for k,d in DE.items(): F[k,p,b,r]=pred('wil',p,b,r,d,LO,LO+N)!=O
    ks=have+list(DE); c=lambda k:np.concatenate([F[k,p,b,r] for p in ps for b in 'XZ']); o=dict(n=len(c(ks[0])),failures={k:int(c(k).sum()) for k in ks},per_run={k:{f'{p}_{b}':int(F[k,p,b,r].sum()) for p in ps for b in 'XZ'} for k in ks},paired={f'{k} vs li':cmpr(c(k),c('li')) for k in have}); 
    if len(have)==2: o['paired']['leak vs blind']=cmpr(c('leak'),c('blind'))
    res['rounds'][r]=o; print(G,'r',r,'shots',o['n'],o['failures']); [print('   ',k,v) for k,v in o['paired'].items()]
rs=list(res['rounds'])
if rs:
    E={k:100*float(np.mean([eps([F[k,p,b,r].mean() for r in rs],N,rs) for p in ps for b in 'XZ'])) for k in OURS+list(DE) if all((k,p,b,r) in F for p in ps for b in 'XZ' for r in rs)}; EB={k:{b:round(100*float(np.mean([eps([F[k,p,b,r].mean() for r in rs],N,rs) for p in ps])),4) for b in 'XZ'} for k in E}
    res['error per round, %, from rounds '+str(rs)]={k:round(v,4) for k,v in E.items()}; res['per basis']=EB; tot={k:int(sum(res['rounds'][r]['failures'][k] for r in rs)) for k in E}; res['failures over all rounds']=tot; al=lambda k:np.concatenate([F[k,p,b,r] for r in rs for p in ps for b in 'XZ']); res['paired over all rounds']={f'{k} vs li':cmpr(al(k),al('li')) for k in OURS if k in E}
    if all(k in E for k in OURS): res['paired over all rounds']['leak vs blind']=cmpr(al('leak'),al('blind'))
    print('error per round',res['error per round, %, from rounds '+str(rs)],'\nper basis',EB,'\nfailures',tot,'\n',res['paired over all rounds'])
json.dump(res,open(OUT,'w'),indent=1)
