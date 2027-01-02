"""Published Willow results of the neural decoder GNN-RNN (Lange et al., repository, results/google_d*.json, logical Z only, about 5000 shots per run length) as an error per round.
Weighted straight line through log(1-2p) from 10 rounds on, runs with p < 0.47. Mine: the Z runs of the one-time tests. Other shots, so the comparison is not shot by shot."""
import json,glob,os,numpy as np
R={}; L=os.environ.get('LANGE_REPO','modular-gnn-rnn-decoder')
for d in (3,5,7):
    for f in sorted(glob.glob(f'{L}/results/google_d{d}_*.json')):
        j=[r for r in json.load(open(f)) if r['decoder']=='nn']; T,p,n=[np.array([r[k] for r in j]) for k in ('rounds','p_L','shots')]; k=(T>=10)&(p<.47); T,p,n=T[k],p[k],n[k]
        s=2*np.sqrt(p*(1-p)/n)/(1-2*p); c,V=np.polyfit(T,np.log(1-2*p),1,w=1/s,cov='unscaled'); R.setdefault(d,{})[os.path.basename(f)[7:-5]]=[float((1-np.exp(c[0]))/2*1e3),float(np.sqrt(V[0,0])*np.exp(c[0])/2*1e3)]
g=lambda f,k:json.load(open('../results/'+f))['error per round, 1e-3'][k]
o={'d=3':dict(gnnrnn=np.mean([v[0] for v in R[3].values()]),mine=g('willow_d3.json','mine')['Z'],mine_labels=g('willow_d3_labels.json','mine_labels')['Z']),'d=5':dict(gnnrnn=np.mean([v[0] for v in R[5].values()]),mine=g('willow_d5_final.json','mine')['Z']),'d=7':dict(gnnrnn=min(v[0] for v in R[7].values()),mine=g('willow_d7.json','mine')['Z'],libra=g('willow_d7.json','li')['Z'])}
err=lambda d:float(np.sqrt(sum(v[1]**2 for v in R[d].values()))/len(R[d])); o['d=3']['gnnrnn_se']=err(3); o['d=5']['gnnrnn_se']=err(5); o['d=7']['gnnrnn_se']=R[7]['d7_q6_7_wide'][1]
json.dump({'what':__doc__,'error per round, 1e-3, logical Z':o,'per code':R},open('../results/willow_gnnrnn.json','w'),indent=1,default=float); print(json.dumps(o,default=float,indent=1))
