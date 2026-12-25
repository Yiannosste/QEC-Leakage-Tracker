"""Second scoring of the 27 simulated test sets (sim2/, final decoder) next to the first one (run1/test) and the older baselines on the same shots. cmp2.py [out.json]"""
import json,numpy as np,os,sys
from scipy.stats import binomtest
SETS=[(d,T,pL) for d in (3,5,7) for T in (10,20,50) for pL in (0,1e-3,2e-3)]
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results',''); off=json.load(open(R+'offline_memory_leak.json')); g=json.load(open(R+'lbm_test_lf1g.json')); g0=json.load(open(R+'lbm_test_lf1.json')); old={(r['d'],r['T'],r['pL']):r for r in json.load(open(R+'leaktrack_sim_test.json'))}
pv=lambda x,y:float(binomtest(int((x&~y).sum()),int((x^y).sum()),.5).pvalue) if (x^y).any() else 1.
out=[]
for i,(d,T,pL) in enumerate(SETS):
    f=f'sim2/set{i}.npz'
    if not os.path.exists(f): print('missing',i); continue
    z=np.load(f); z1=np.load(f'run1/test/set{i}.npz'); O=z['obs']; n=len(O); me=(z['llr']>0)!=O; bl=(z['blind']>0)!=O; m1=(z1['llr']>0)!=O; k=[x for x in off if (off[x]['d'],off[x]['T'],off[x]['pL'])==(d,T,pL)][0]
    row=dict(d=d,T=T,pL=pL,n=n,ours=int(me.sum()),ours_first_scoring=int(m1.sum()),p_first_scoring=pv(m1,me),blind_dp=int(bl.sum()),p_blind_dp=pv(bl,me),ms_per_round=round(float(z['t_llr'])/n/T*1e3,3))
    src={a:off[k][a] for a in ('mwpm','corr','bm','bposd','ml') if a in off[k]}; src['leakflag']=g[k]['lbm']
    for a in g0[k]:
        if 'oracle' in a and isinstance(g0[k][a],dict): src['oracle']=g0[k][a]
    for a,v in src.items():
        if 'fail_idx' not in v: continue
        o=np.zeros(20000,bool); o[v['fail_idx']]=True; o=o[:n]; row[a]=int(o.sum()); row['p_'+a]=pv(o,me)
    out.append(row); print(' '.join(f'{a}={v:.0e}' if a[:2]=='p_' else f'{a}={v}' for a,v in row.items()))
L=[r for r in out if r['pL']>0]; print('with leakage: against belief matching, fewer by',sorted(round(1-r['ours']/r['bm'],2) for r in L)); print('sets with leakage where ours < told belief matching:',sum(r['ours']<r['oracle'] for r in L if 'oracle' in r),'of',sum('oracle' in r for r in L),'| < LeakFlag:',sum(r['ours']<r['leakflag'] for r in L),'of',len(L)); print('sum first',sum(r['ours_first_scoring'] for r in L),'final',sum(r['ours'] for r in L))
if len(sys.argv)>1: json.dump(out,open(sys.argv[1],'w'),indent=1)
