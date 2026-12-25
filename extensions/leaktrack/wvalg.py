"""Willow validation (shots 20000..24999): my models next to Google's decoders on the same shots. CHIP=wil PATCH=.. wvalg.py basis round,round model.pkl ..   (uses and fills the cache of evx2.py)"""
import sys; A=sys.argv[1:]; sys.argv=['x','wil',A[0],'99',A[2]]
import pairx; from pairx import *; from lt11 import as11 as as10; import wilpipe
b,rs,fs=A[0],[int(x) for x in A[1].split(',')],A[2:]; S='wil'; fit=fitof(S,b); os.makedirs('innov/val',exist_ok=True); T={}
for r in rs:
    D,O,_=data(S,P,b,r,20000,25000); O=O.ravel().astype(bool); g={k:wilpipe.pred(S,P,b,r,d,20000,25000)!=O for k,d in wilpipe.ev72.DECS.items()}; row=[]
    for f in fs:
        nm=os.path.basename(f)[:-4]; q=f'innov/val/{S}_{b}_{nm}_r{r}_5000.npz'
        if not os.path.exists(q):
            z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m,a=as10(M[r]),pv.args(M[r],r); t=time.process_time(); u=[cas(m,D[i:i+1000],a) for i in range(0,len(D),1000)]; t=time.process_time()-t; l,e=np.concatenate([x[0] for x in u]),np.concatenate([x[1] for x in u]); np.savez(q,l=l,e=e,w=(l>0)!=O,t=t)
        w=np.load(q); row.append((nm,int(w['w'].sum()),float(w['e'].mean()),float(w['t'])/5000/r*1e6)); g[nm]=w['w']
    for k,v in g.items(): T[k]=T.get(k,0)+int(v.sum())
    print(P,b,'r',r,'| Google',{k:int(v.sum()) for k,v in g.items() if k in wilpipe.ev72.DECS},'| mine',' '.join('%s %d (evidence %.3f, %.0f us per round)'%x for x in row),'| sums so far',T,flush=True)
