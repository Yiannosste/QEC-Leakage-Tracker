"""Table of the one-time ibm_berlin test. berlin_sum.py FROZEN_berlin.json out.json [gnn folder]
Per patch and in total: failures of every version, of the neural decoder GNN-RNN (Lange et al.) and of the other decoders, paired where the answers per shot exist (exact McNemar, paired bootstrap over shots)."""
import sys,json,os,numpy as np; from scipy.stats import binomtest,norm
J=json.load(open(sys.argv[1])); gd=sys.argv[3] if len(sys.argv)>3 else None; Ts=J['rounds']; PS=sorted({r['patch'] for r in J['models']}); VS=list(dict.fromkeys(r['version'] for r in J['models'])); W={}; U=np.load('../results/uml_memory_d3_u1_test_wrong.npz')
pub={'memory_d3_q85':[704,1207,2063,2719,3595],'memory_d3_q36':None,'memory_d5_q85':[904,1932,3224,4111,4846]}
for P in PS:
    for i,T in enumerate(Ts):
        for v in VS:
            f=f"{J['out']}/{P}_T{T}_{v}.npz"
            if os.path.exists(f): W[P,T,v]=np.load(f)['wrong']
        f=f'berlin/uml/{P}/T{T}/offline_test_wrong.npz'
        if os.path.exists(f):
            z=np.load(f)
            for k in ('mwpm','corr','bm','ml'):
                if k in z: W[P,T,k]=z[k].astype(bool)
        if '_d3' in P: W[P,T,'uml']=np.unpackbits(U[f'{P}_T{T}'])[:len(W[P,T,'bm'])].astype(bool)
        if gd:
            for f in (f'{gd}/{P}/T{T}/gnn_test_wrong.npy',f'{gd}/{P}_T{T}_gnn_test_wrong.npy'):
                if os.path.exists(f): W[P,T,'gnnrnn']=np.load(f).astype(bool)
def pair(a,b,ps,rng=np.random.default_rng(0)):
    ks=[(P,T) for P in ps for T in Ts if (P,T,a) in W and (P,T,b) in W]
    if not ks: return None
    x=y=n1=n2=0; bx=np.zeros(4000); by=np.zeros(4000)
    for P,T in ks:
        u,v=W[P,T,a],W[P,T,b]; n=len(u); c=[int((u&v).sum()),int((u&~v).sum()),int((~u&v).sum())]; x+=u.sum(); y+=v.sum(); n1+=c[1]; n2+=c[2]
        q=rng.multinomial(n,[c[0]/n,c[1]/n,c[2]/n,1-sum(c)/n],4000); bx+=q[:,0]+q[:,1]; by+=q[:,0]+q[:,2]
    r=bx/by-1; return dict(runs=len(ks),a=int(x),b=int(y),only_a=n1,only_b=n2,change=float(x/y-1),ci=[float(t) for t in np.percentile(r,[2.5,97.5])],p=float(binomtest(n1,n1+n2).pvalue))
R=dict(counts={},pairs={})
for (P,T,v),w in W.items(): R['counts'].setdefault(P,{}).setdefault(v,{})[T]=int(w.sum())
for g,ps in [(P,[P]) for P in PS]+[('d3',[P for P in PS if '_d3' in P]),('all',PS)]:
    for a,b in [('lab','gnnrnn'),('v3','gnnrnn'),('v1','gnnrnn'),('lab','blind'),('v3','v1'),('lab','v3'),('lab','bm'),('v3','bm'),('v1','bm'),('lab','ml'),('lab','uml')]:
        x=pair(a,b,ps)
        if x: R['pairs'][f'{g}: {a} vs {b}']=x; print(g,a,b,x)
json.dump(R,open(sys.argv[2],'w'),indent=1)
for P in R['counts']:
    for v,c in R['counts'][P].items(): print(P,v,[c.get(T) for T in Ts],sum(c.values()))
