"""What else happens when two neighbouring checks fire one after the other in the order that no ordinary error allows? Third cumulants, real shots minus shots of the learned model.
three.py fit.pkl r shots"""
import sys; from gev import *; from fsamp import fsample
f,r,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(5)
D,_,_=data(S,p,b,r,0,min(n,25000)); D=D[:,m.key]; Dm=[fsample(m,a,n,rng,mode=='leak')[0][:,m.key] for _ in range(3)]; X=m.xyz; ts=np.unique(X[:,2]); loc=[l for l in sorted(set(map(tuple,X[:,:2]))) if ((X[:,:2]==l).all(1)).sum()>=len(ts)-2]; ix=np.array([[np.nonzero((X[:,0]==l[0])&(X[:,1]==l[1])&(X[:,2]==t))[0][0] for t in ts[1:-1]] for l in loc]); nl=len(loc); loc=np.array(loc)
def cube(Y): C=Y[:,ix.ravel()].reshape(len(Y),nl,-1).astype(np.float32); return C-C.mean(0)
R=cube(D); G=[cube(y) for y in Dm]
c1=lambda C:np.einsum('sat,sbt->ab',C[:,:,:-1],C[:,:,1:],optimize=True)/len(C)/(C.shape[2]-1)
e=c1(R)-np.mean([c1(g) for g in G],0); mo=np.mean([c1(g) for g in G],0); dist=np.sqrt(((loc[:,None]-loc[None])**2).sum(-1)); sel=[(i,j) for i in range(nl) for j in range(nl) if .5<dist[i,j]<1.5 and mo[i,j]<3e-4]; print('reverse pairs',len(sel),'excess x1000: mean %.3f'%(1e3*np.mean([e[i,j] for i,j in sel])),'model %.3f'%(1e3*np.mean([mo[i,j] for i,j in sel])))
def third(C,i,j): # E[A_t B_{t+1} C_c,t+s], s=-1..2
    q=C[:,i,1:-2]*C[:,j,2:-1]; return np.stack([np.einsum('st,sct->c',q,C[:,:,1+s:C.shape[2]-2+s],optimize=True)/len(C)/q.shape[1] for s in (-1,0,1,2)],1)
acc={}
for i,j in sel:
    k=third(R,i,j)-np.mean([third(g,i,j) for g in G],0); d=loc[j]-loc[i] # rotate so that B-A is (1,1): bring to a common frame
    rot={(1,1):np.eye(2),(-1,1):np.array([[0,1],[-1,0]]),(1,-1):np.array([[0,-1],[1,0]]),(-1,-1):-np.eye(2)}[tuple(np.round(d).astype(int))]
    for c in range(nl):
        v=np.round(rot@(loc[c]-loc[i])).astype(int)
        if np.abs(v).max()<=3: acc.setdefault(tuple(v),[]).append(k[c]/e[i,j])
print('A at (0,0) in round t, B at (1,1) in round t+1. Share of the extra events in which another check fires too, rounds t-1, t, t+1, t+2 (0 = never, 0.5 = coin)')
for v in sorted(acc,key=lambda v:(np.hypot(v[0]-.5,v[1]-.5))):
    q=np.array(acc[v]); print('  ',v,'pairs',len(q),' '.join('%+.2f+-%.2f'%(x,y) for x,y in zip(np.median(q,0),q.std(0)/np.sqrt(len(q)))))
