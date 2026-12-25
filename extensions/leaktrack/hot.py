"""Are there shots in which one spot of the chip is far noisier than usual? Counts the detections of every check, and of every pair of neighbouring checks, in every shot, real shots against shots drawn from the learned model.
hot.py sample basis model.pkl rounds real_shots model_shots out.npz     (labels are used only to count the failures at the end)"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from lt11 import as11; from fsamp2 import fsample2; import stim,g72
S,b,f,r,nr,nm,out=A[0],A[1],A[2],int(A[3]),int(A[4]),int(A[5]),A[6]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m,a=as11(M[r]),pv.args(M[r],r)
D,O,_=data(S,P,b,r,0,nr); Q=[fsample2(M[r],a,10000,np.random.default_rng(901+i)) for i in range(nm//10000)]; D2=np.concatenate([q[0] for q in Q]); O2=np.concatenate([np.asarray(q[1]).ravel() for q in Q]).astype(bool); O=O.ravel().astype(bool)
def dec(D): q=[cas(m,D[i:i+1000],a) for i in range(0,len(D),1000)]; return np.concatenate([x[0] for x in q]),np.concatenate([x[1] for x in q])
l,e=dec(D); l2,e2=dec(D2); w,w2=(l>0)!=O,(l2>0)!=O2; print('failures real %d of %d, model %d of %d'%(w.sum(),len(w),w2.sum(),len(w2)),flush=True)
c=stim.Circuit.from_file(g72.path(S,P,b,r)+'/circuit_noisy_si1000.stim').get_detector_coordinates(); T=max(int(v[2]) for v in c.values()); xy=sorted({(v[0],v[1]) for v in c.values() if int(v[2])==T//2}); ix={}
for k,v in c.items(): ix[(round(v[0],2),round(v[1],2)),int(v[2])]=k
N=lambda D:np.stack([D[:,[ix[q,t] for t in range(2,T-1)]].sum(1) for q in xy],1).astype(np.int16)
n,n2=N(D),N(D2); np.savez_compressed(out,n=n,n2=n2,l=l,l2=l2,e=e,e2=e2,O=O,O2=O2,xy=np.array(xy)); print('saved',out)
