"""One level finer than allfine.py: cut 1e-5 with 3000 states for the shots whose fine answer is not sure (|log-odds| below T). Validation shots, engine lt11.
CHIP=wil PATCH=.. finer.py sample basis round,round model.pkl T [shots]"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from lt11 import as11
S,b,rs,f,T=A[0],A[1],[int(x) for x in A[2].split(',')],A[3],float(A[4]); n=int(A[5]) if len(A)>5 else 5000; fit=fitof(S,b); z=pickle.load(open(f,'rb')); nm=os.path.basename(f)[:-4]
for r in rs:
    y=np.load(f'innov/val/{S}_{b}_{nm}_r{r}_5000_fine.npz'); o=f'innov/val/{S}_{b}_{nm}_r{r}_{n}_finer.npz'; D,O,_=data(S,P,b,r,20000,20000+n); O=O.ravel().astype(bool); l=y['l'][:n].copy(); e=y['e'][:n].copy(); ix=np.flatnonzero(np.abs(l)<T); l0=l.copy(); e0=e.copy()
    pv,M,_x=loadany(S,b,[r],z,fit); m,a=as11(M[r]),pv.args(M[r],r); t=time.process_time(); u=[m.run(D[ix[i:i+100]],K=3000,dcut=1e-5,delta=1e-6,flo=1e-3,**a)[:2] for i in range(0,len(ix),100)]; t=time.process_time()-t
    l[ix]=np.concatenate([x[0] for x in u]); e[ix]=np.concatenate([x[1] for x in u]); np.savez(o,l=l,e=e,T=T,t=t); w0,w=(l0>0)!=O,(l>0)!=O
    print(P,b,'r',r,'shots',n,'fine %d | finer %d (fixed %d, broken %d) on %.1f %% of the shots, %.0f us per round there | evidence %+.3f'%(w0.sum(),w.sum(),(w0&~w).sum(),(w&~w0).sum(),100*len(ix)/n,t/len(ix)/r*1e6,float((e-e0)[ix].mean())),'| with threshold',{k:int(((np.where(np.abs(l0)<k,l,l0)>0)!=O).sum()) for k in (2,3,5,8,10) if k<=T},flush=True)
