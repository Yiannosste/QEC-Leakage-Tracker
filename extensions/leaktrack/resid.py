"""What does the learned noise model still miss? For every pair of checks and every time lag: the covariance of the detections, real shots against shots drawn from the model. No labels.
resid.py sample basis model.pkl rounds real_shots model_shots out.npz      (CHIP=wil PATCH=.. for Willow)"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from lt10 import as10; from fsamp2 import fsample2; import stim,g72
S,b,f,r,nr,nm,out=A[0],A[1],A[2],int(A[3]),int(A[4]),int(A[5]),A[6]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m,a=as10(M[r]),pv.args(M[r],r)
D=data(S,P,b,r,0,nr)[0]; t=time.time(); D2=np.concatenate([fsample2(M[r],a,10000,np.random.default_rng(901+i))[0] for i in range(nm//10000)]); print('sampled',len(D2),round(time.time()-t),'s',flush=True)
c=stim.Circuit.from_file(g72.path(S,P,b,r)+'/circuit_noisy_si1000.stim').get_detector_coordinates(); T=max(int(v[2]) for v in c.values()); xy=sorted({(v[0],v[1]) for v in c.values() if int(v[2])==T//2}); ix={}
for k,v in c.items(): ix[(round(v[0],2),round(v[1],2)),int(v[2])]=k
n=len(xy); t0,t1=3,T-3; I=np.array([[ix[q,t] for q in xy] for t in range(t0,t1+1)]); L=12; print('checks',n,'layers used',t0,t1,flush=True)
def cov(D):
    """mean over the rounds of the covariance for every lag, and its error over 20 blocks of shots"""
    B=np.array_split(np.arange(len(D)),20); R=[]
    for g in B:
        X=np.stack([D[g][:,I[k]] for k in range(len(I))],1).astype(np.float32); X-=X.mean(0,keepdims=True); R.append([np.mean([X[:,k].T@X[:,k+l]/len(g) for k in range(len(I)-l)],axis=0) for l in range(L+1)])
    R=np.array(R); return R.mean(0),R.std(0,ddof=1)/np.sqrt(len(B))
C,s=cov(D); C2,s2=cov(D2); sd=np.sqrt(s*s+s2*s2); Z=(C-C2)/sd
w,w2=[X.sum(1).astype(float) for X in (D,D2)]; print('detections per shot: real %.2f model %.2f | variance real %.2f model %.2f, ratio %.3f +- %.3f'%(w.mean(),w2.mean(),w.var(),w2.var(),w.var()/w2.var(),np.sqrt(2/len(w)+2/len(w2))))
np.savez_compressed(out,C=C,C2=C2,s=s,s2=s2,xy=np.array(xy)); X=np.array(xy); dist=np.hypot(*(X[:,None]-X[None]).transpose(2,0,1))
for l in range(L+1):
    g=np.triu(np.ones((n,n),bool),1) if l==0 else np.ones((n,n),bool); q=[]
    for lo,hi in ((-1,.1),(.1,3),(3,5),(5,9),(9,99)):
        h=g&(dist>lo)&(dist<=hi)
        if h.sum(): q.append('d<=%g: n %d sum of the difference %+.5f (model sum %.5f) |z|>4: %d'%(hi,h.sum(),(C-C2)[l][h].sum(),C2[l][h].sum(),(np.abs(Z[l][h])>4).sum()))
    print('lag',l,' | '.join(q))
o=np.argsort(-np.abs(Z).ravel())[:30]
for q in o: l,i,j=np.unravel_index(q,Z.shape); print('lag',l,xy[i],xy[j],'real %.5f model %.5f z %.1f'%(C[l,i,j],C2[l,i,j],Z[l,i,j]))
