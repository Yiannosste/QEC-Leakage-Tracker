import json,numpy as np,glob,os,sys
from scipy.stats import binomtest
SETS=[(d,T,pL) for d in (3,5,7) for T in (10,20,50) for pL in (0,1e-3,2e-3)]
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results',''); off=json.load(open(R+'offline_memory_leak.json')); g=json.load(open(R+'lbm_test_lf1g.json')); g0=json.load(open(R+'lbm_test_lf1.json'))
out=[]
for i,(d,T,pL) in enumerate(SETS):
    f=f'run1/test/set{i}.npz'
    if not os.path.exists(f): continue
    z=np.load(f); n=len(z['obs']); me=(z['llr']>0)!=z['obs']; k=[x for x in off if (off[x]['d'],off[x]['T'],off[x]['pL'])==(d,T,pL)][0]
    row=dict(d=d,T=T,pL=pL,n=n,ours=int(me.sum()))
    src={a:off[k][a] for a in ('mwpm','corr','bm','bposd','ml') if a in off[k]}; src['leakflag']=g[k]['lbm']; 
    for a in g0[k]:
        if 'oracle' in a and isinstance(g0[k][a],dict): src['oracle']=g0[k][a]
    for a,v in src.items():
        if 'fail_idx' not in v: continue
        o=np.zeros(20000,bool); o[v['fail_idx']]=True; o=o[:n]; b=int((o&~me).sum()); c=int((me&~o).sum())
        row[a]=int(o.sum()); row['p_'+a]=binomtest(b,b+c,.5).pvalue if b+c else 1.
    if len(z['blind']): row['blind_dp']=int(((z['blind']>0)!=z['obs']).sum())
    out.append(row); print(' '.join(f'{a}={v:.0e}' if a[:2]=='p_' else f'{a}={v}' for a,v in row.items()))
json.dump(out,open('cmp.json','w'),indent=1)
