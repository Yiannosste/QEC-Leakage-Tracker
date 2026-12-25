"""Collects what the decoder found on its own (error groups) into one results file: swaps, second count, closure, validation.  groupsjson.py out.json"""
import sys; O=sys.argv[1]; sys.argv=['x']; import pickle,json,glob,numpy as np
from collections import defaultdict
from scipy.stats import spearmanr
from pairx import rates
P='d5_at_q5_5'; res={'chip':'Google 72 qubits, d=5, d5_at_q5_5','labels_used':False}
res['swaps']=json.load(open('innov/swaps4.json')); res['missing_halves_of_swaps']=json.load(open('innov/swaphalf.json'))   # swap4.py, swaphalf.py
def owner(k):
    s={(int(x),int(y)) for x,y,t in k}; o=[(x,y) for x in range(1,10) for y in range(1,10) if (x+y)%2==0 and s<={(x+1,y),(x-1,y),(x,y+1),(x,y-1)}]; return o
for S,t1,t2,s in (('sample_07','s07f','s07f2','07'),('sample_11','s11','s112','11')):
    d={}; R={}
    for b in 'XZ':
        z=pickle.load(open(f'gfit4/{S}_{P}_{b}.pkl','rb')); ix=np.nonzero(z['isx'])[0]; d['pairs_added_'+b]=len(ix)
        for i in ix: k=z['ci'][i]; k=k if isinstance(k,tuple) else tuple(k); R.setdefault(k[2],{}); R[k[2]][b]=R[k[2]].get(b,0.)+float(np.mean(z['p'][i]))
    both=[k for k in R if len(R[k])==2]; x=np.array([R[k]['X'] for k in both]); y=np.array([R[k]['Z'] for k in both]); d.update(patterns_in_both=len(both),rate_per_round_X=round(float(x.sum()),4),rate_per_round_Z=round(float(y.sum()),4),rank_correlation_X_Z=round(float(spearmanr(x,y)[0]),3))
    z=pickle.load(open(f'gfit4/{S}_{P}_X.pkl','rb')); r=rates(t2,'X',3.); new={k:v for k,v in r.items() if k not in z['cl']}; G=defaultdict(lambda:[0,0.,0.])
    for (k,o),(rt,zz) in new.items():
        w=owner(k); n=len({(a,b) for a,b,t in k})
        if len(w)==1 and n>=3: g=G[w[0]]; g[0]+=1; g[1]+=rt; g[2]=max(g[2],zz)
    top=sorted(new.items(),key=lambda u:-u[1][1])[:6]
    d['second_count']=dict(files=len(glob.glob(f'cooc/{t2}_X_real_r*.npz')),new_groups=len(new),rate_per_round=round(sum(v[0] for v in new.values()),5),strongest=[dict(z=round(v[1],1),rate=float('%.2g'%v[0]),detectors_x_y_round=[[int(a) for a in q] for q in k[0]]) for k,v in top],around_one_data_qubit=dict(groups=sum(g[0] for g in G.values()),rate_per_round=round(sum(g[1] for g in G.values()),5),qubits=[dict(qubit=list(q),groups=g[0],rate=float('%.2g'%g[1]),largest_z=round(g[2],1)) for q,g in sorted(G.items(),key=lambda u:-u[1][1])]))
    res[S]=d; print(S,{k:v for k,v in d.items() if k!='second_count'},d['second_count']['new_groups'],d['second_count']['around_one_data_qubit'])
cl={}
for tag,n in (('v3_07','without groups'),('v41_07','with groups')):
    for b in 'XZ':
        z=json.load(open(f'clos/{tag}_{b}.json'))
        for r,v in z.items(): a,na=v['real']; c,nc=v['model']; q=(a/na)/(c/nc); cl[f'{n}, {b}, {r} rounds']=dict(failures_real=a,failures_model=c,shots=na,ratio=round(q,3),error=round(q*(1/a+1/c)**.5,3))
res['closure_sample_07']=cl; res['validation_failures']={"sample_07, 50 000 shots":{"without groups":4924,"one pass":4777,"two passes":4786},"sample_11, 60 000 shots":{"without groups":7159,"one pass":7017},"Willow d=7, 30 000 shots":{"without groups":1094,"one pass":973}}
json.dump(res,open(O,'w'),indent=1)
