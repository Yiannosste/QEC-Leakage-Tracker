"""Error histories of real shots and of model shots, saved for a look at groups of faults (Willow d=7).  clus.py sample basis model.pkl round real|model shots ns out.npz"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from fsamp2 import fsample2; from psample import histories
S,b,f,r,what,n,ns,out=A[0],A[1],A[2],int(A[3]),A[4],int(A[5]),int(A[6]),A[7]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m=M[r]; a=pv.args(m,r); X=np.round(m.xyz[:,:3]).astype(int); T0=X[:,2].min(); mp=np.asarray(a['mp'])
have=set(); 
for k,g in zip(pv.o.ci,_x): pass
if what=='real': D=data(S,P,b,r,0,n)[0]
else: D=fsample2(m,a,n,np.random.default_rng(4321))[0]
t=time.time(); I=[]; E=[]; L=[]
for i in range(0,n,500): x,l,e=histories(m,D[i:i+500],a,ns,0,None,mf=200); k=int((x>=0).sum(2).max()); I.append(x[:,:,:max(k,1)].astype(np.int32)); E.append(e); L.append(l)
w=max(x.shape[2] for x in I); I=np.concatenate([np.pad(x,((0,0),(0,0),(0,w-x.shape[2])),constant_values=-1) for x in I]); cen=np.array([np.mean(X[list(D_)][:,:2],0) for D_,o,_ in m.mech]); lay=np.array([X[list(D_)][:,2].min()-T0 for D_,o,_ in m.mech]); size=np.array([len(D_) for D_,o,_ in m.mech])
np.savez_compressed(out,I=I,cen=cen,lay=lay,size=size,mp=mp,nm=len(m.mech),R=X[:,2].max()-T0+1,llr=np.concatenate(L),ev=np.concatenate(E),pairs=np.array([bool(getattr(m,'nbase',len(m.mech))<=i) for i in range(len(m.mech))])); print(S,b,r,what,n,'shots',round(time.time()-t),'s, faults per history %.1f'%(I>=0).sum(2).mean())
