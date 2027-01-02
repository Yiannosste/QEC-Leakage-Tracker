"""When and where do the extra failures of the chip happen? For every failing shot I draw error stories for the true logical value and for the wrong one. The errors in which the two differ are the logical error.
Its place in time is compared between failing real shots and failing shots drawn from the learned model. Uses the true label, only for this diagnosis.
whenfail.py sample basis model.pkl round real_shots model_shots out.npz"""
import sys; A=sys.argv[1:]; sys.argv=['x']
from pairx import *; from lt11 import as11; from fsamp2 import fsample2; from psample import histories
S,b,f,r,nr,nm,out=A[0],A[1],A[2],int(A[3]),int(A[4]),int(A[5]),A[6]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,isx=loadany(S,b,[r],z,fit); m=M[r]; a=pv.args(m,r); m1=as11(m); t0=time.time()
ne=len(m.mech); tm=np.array([m.xyz[list(d),2].mean() for d,o,p in m.mech]); lay=np.clip(np.round(tm-m.xyz[:,2].min()).astype(int),0,r)
def run(D,O):
    l=np.concatenate([cas(m1,D[i:i+1000],a)[0] for i in range(0,len(D),1000)]); w=np.nonzero((l>0)!=O)[0]; N=[]
    for mode in (1,2):
        ids=histories(m,D[w],a,ns=32,mode=mode,labels=O[w])[0]; C=np.zeros((len(w),ne+1),np.float32)
        for i in range(len(w)): x=ids[i].ravel(); x=x[x>=0]; np.add.at(C[i],np.minimum(x,ne),1/32)
        N.append(C)
    return w,l[w],N[0],N[1]
D,O,_=data(S,P,b,r,0,nr); O=O.ravel().astype(bool); R=run(D,O); D2,O2=fsample2(m,a,nm,np.random.default_rng(77+r)); O2=np.asarray(O2).ravel().astype(bool); Q=run(D2,O2)
def prof(T,W): d=np.abs(T-W)[:,:ne]; return np.stack([d[:,lay==t].sum(1) for t in range(r+1)],1)
pr,pq=prof(R[2],R[3]),prof(Q[2],Q[3]); print(S,b,'r',r,'failures real %d of %d, model %d of %d'%(len(R[0]),nr,len(Q[0]),nm),'%.0f s'%(time.time()-t0))
def show(nm,p): s=p/np.maximum(p.sum(1,keepdims=True),1e-9); print('%-28s'%nm,' '.join('%5.1f'%x for x in s.sum(0)))
print('share of the logical error by layer, summed over the failing shots (real, model scaled to the same number of shots, difference)'); s=lambda p:(p/np.maximum(p.sum(1,keepdims=True),1e-9)); a1,a2=s(pr).sum(0),s(pq).sum(0)*nr/nm
v1,v2=(s(pr)**2).sum(0),(s(pq)**2).sum(0)*(nr/nm)**2
for nmn,x in (('real',a1),('model',a2),('difference',a1-a2),('z',(a1-a2)/np.sqrt(v1+v2))): print('%-11s'%nmn,' '.join('%6.1f'%y for y in x))
np.savez_compressed(out,Rt=R[2],Rw=R[3],Qt=Q[2],Qw=Q[3],lay=lay,tm=tm,lr=R[1],lq=Q[1],wr=R[0],nr=nr,nm=nm); pickle.dump(list(m.ck),open(out.replace('.npz','.ck'),'wb'))
