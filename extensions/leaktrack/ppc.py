"""posterior predictive check: do shots sampled from the learned model look like the real ones? ppc.py fit.pkl r shots"""
import sys; from gev import *; from selfev import sample
f,r,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(3)
a2=dict(a); T=np.asarray(a['T']); a2['T']=T if T.ndim==3 else T[:,0]
Ds,Os=sample(m,a2,n,rng,mode=='leak'); D,O,Q=data(S,p,b,r,20000,20000+min(n,5000)); X=m.xyz; loc=np.array(sorted(set(map(tuple,X[:,:2])))); ix=np.array([[np.nonzero((X[:,0]==l[0])&(X[:,1]==l[1])&(X[:,2]==t))[0] for t in np.unique(X[:,2])] for l in loc],dtype=object)
def cube(D):
    C=np.zeros((len(D),len(loc),len(np.unique(X[:,2]))),np.float32); D=D[:,m.key]
    for i,row in enumerate(ix):
        for j,k in enumerate(row):
            if len(k): C[:,i,j]=D[:,k[0]]
    return C
def st(D,name):
    C=cube(D); t=D.sum(1).astype(float); W=5; w=np.stack([C[:,:,k:k+W].sum(2) for k in range(1,C.shape[2]-W)],2); dist=((loc[:,None]-loc[None])**2).sum(-1); near=(dist<=8).astype(np.float32); bl=np.einsum('ij,sjk->sik',near,w); 
    q=C.mean((0,2)); c1=[float(np.mean([np.cov(C[:,i,1:-1-L].ravel(),C[:,i,1+L:-1].ravel())[0,1]/(q[i]*(1-q[i])) for i in range(len(loc))])) for L in (1,2,3,5,10,20)]
    far=[(i,j) for i in range(len(loc)) for j in range(i) if dist[i,j]>=20]; tt=C[:,:,1:-1].sum(2); cf=np.mean([np.corrcoef(tt[:,i],tt[:,j])[0,1] for i,j in far]) if far else 0
    print('%-6s'%name,'rate %.4f'%D.mean(),'var/mean %.2f'%(t.var()/t.mean()),'time correlation at lag 1,2,3,5,10,20',np.round(c1,4),'far checks, whole shot %.4f'%cf,'| check fires 5 of 5: %.4f, 4+ of 5: %.4f'%((w>=5).mean(),(w>=4).mean()),'| fullest 5-round neighbourhood: mean %.2f 95%% %.1f 99%% %.1f'%(bl.max((1,2)).mean(),*np.quantile(bl.max((1,2)),[.95,.99])),flush=True)
st(D,'real'); st(Ds,'model')
k=min(n,400); a=dict(a); l,e=as6(m).run(D[:k],blind=mode!='leak',K=1000,dcut=1e-3,delta=1e-4,flo=1e-3,**a); l2,e2=as6(m).run(Ds[:k],blind=mode!='leak',K=1000,dcut=1e-3,delta=1e-4,flo=1e-3,**a)
print('evidence: real %.2f sd %.2f, model %.2f sd %.2f'%(e.mean(),e.std(),e2.mean(),e2.std()),'failures: real',int(((l>0)!=O[:k]).sum()),'exp %.0f'%(1/(1+np.exp(np.abs(l)))).sum(),'model',int(((l2>0)!=Os[:k]).sum()),'exp %.0f'%(1/(1+np.exp(np.abs(l2)))).sum())
