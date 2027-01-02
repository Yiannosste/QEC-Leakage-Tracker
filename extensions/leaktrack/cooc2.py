"""Pairs of faults that come together, counted in error histories drawn from the posterior, without labels. All bulk rounds of one file are added up.
cooc2.py sample basis model.pkl round real|model first shots ns out.npz [mode: 0 no label (default), 1 given the true logical bit]
Out: for every pair of fault patterns (a, b, lag 0 or 1 round) the count per shot and the count expected for independent faults."""
import sys; from pairx import *; from fsamp2 import fsample2; from psample import histories; import numba as nb
S,b,f,r,what,lo,n,ns,out=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),sys.argv[5],int(sys.argv[6]),int(sys.argv[7]),int(sys.argv[8]),sys.argv[9]; MODE=int(sys.argv[10]) if len(sys.argv)>10 else 0
fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m=M[r]; a=pv.args(m,r); t=time.time(); X=np.round(m.xyz[:,:3]).astype(int); T0=X[:,2].min(); nm=len(m.mech); mp=np.asarray(a['mp'])
def nkey(D,o): l=min(X[x,2] for x in D); return tuple(sorted((int(X[x,0]),int(X[x,1]),int(X[x,2]-l)) for x in D)),int(o)
ks=[nkey(D,o) for D,o,_ in m.mech]; t0=np.array([min(X[x,2] for x in D)-T0 for D,o,_ in m.mech]); R=X[:,2].max()-T0+1; ok=(t0>=2)&(t0<=R-5) # away from both ends
names=sorted({k for k,g in zip(ks,ok) if g}); ix={k:i for i,k in enumerate(names)}; nc=len(names); cl=np.array([ix.get(k,-1) if g else -1 for k,g in zip(ks,ok)]); cen=np.array([np.mean([c[:2] for c in k[0]],0) for k in names]); near=np.hypot(cen[:,None,0]-cen[None,:,0],cen[:,None,1]-cen[None,:,1])<=float(os.environ.get('NEAR','3.7'))
@nb.njit(cache=False)
def acc(I,cl,t0,near,C,F,nm):
    n,ns,w=I.shape
    for i in range(n):
        for k in range(ns):
            row=I[i,k]; u=[x for x in row if x>=0 and x<nm and cl[x]>=0]
            for x in u: F[cl[x]]+=1
            for x in range(len(u)):
                for y in range(x+1,len(u)):
                    p,q=u[x],u[y]; d=t0[q]-t0[p]
                    if d<0: p,q=q,p; d=-d
                    if d>1 or not near[cl[p],cl[q]]: continue
                    a,b=cl[p],cl[q]
                    if d==0 and a>b: a,b=b,a
                    C[a,b,d]+=1
@nb.njit(cache=False)
def expc(cl,t0,near,mp,E,nm):
    for p in range(nm):
        if cl[p]<0: continue
        for q in range(nm):
            if cl[q]<0 or p==q: continue
            d=t0[q]-t0[p]
            if d<0 or d>1 or not near[cl[p],cl[q]]: continue
            if d==0 and cl[p]>=cl[q]: continue
            E[cl[p],cl[q],d]+=mp[p]*mp[q]
C=np.zeros((nc,nc,2),np.float64); E=np.zeros((nc,nc,2)); F=np.zeros(nc); expc(cl,t0,near,mp,E,nm)
if what=='real': D,O=data(S,P,b,r,lo,lo+n)[:2]
else: D,O=fsample2(m,a,n,np.random.default_rng(9000+lo+r))
O=np.asarray(O).ravel().astype(np.uint8)
for i in range(0,n,500): x,l,e=histories(m,D[i:i+500],a,ns,MODE,O[i:i+500],mf=160); acc(x,cl,t0,near,C,F,nm)
pf=np.bincount(cl[cl>=0],weights=mp[cl>=0],minlength=nc); rounds=np.unique(t0[cl>=0]).size; pickle.dump(names,open(out.replace('.npz','.names'),'wb')); tmp=os.path.join(os.path.dirname(out),'tmp_'+os.path.basename(out)); np.savez_compressed(tmp,C=C/ns/n,E=E,F=F/ns/n,pf=pf,n=n,rounds=rounds); os.replace(tmp,out) # the other basis waits for this file, so it must appear only when it is complete
print(S,b,'r',r,what,'bulk rounds',rounds,'classes',nc,'faults per shot %.3f expected %.3f | close pairs per shot %.4f expected %.4f ratio %.3f'%(F.sum()/ns/n,pf.sum(),C.sum()/ns/n,E.sum(),C.sum()/ns/n/E.sum()),'%.0f s'%(time.time()-t),flush=True)
