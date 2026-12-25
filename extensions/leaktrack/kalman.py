"""Follows the drift of the noise from simple counts of the detection events: no decoding, no labels, seconds of work.
For a set S of one or two detectors let z(S) = -1/2 log(1 - 2 P(odd number of events in S)). For independent errors z(S) is the SUM of the same quantity
over all error classes that flip S an odd number of times, so it is linear in the (log) rates. The change of z between the runs that taught the model and the
new run is then a linear measurement of the change of all rates, and the answer is one Kalman filter update: prior = every rate may move by a factor of about 1 +- sig.
moments(..) -> per shot means of the parities; update(z, new, ref) -> a copy of the model file with moved rates."""
import numpy as np, copy
def sets(ch,maxd=2.3,lags=(0,1)):
    n=len(ch); q=np.array(ch); d=np.hypot(*(q[:,None]-q[None]).transpose(2,0,1)); F=[(i,i,0) for i in range(n)]
    for l in lags: F+=[(i,j,l) for i in range(n) for j in range(n) if d[i,j]<=maxd and (j>i if l==0 else True)]
    return np.array(F)
def moments(E,F,first=3,last=4,block=1000):
    """E: shots x layers x checks (0/1). Returns the mean parity of every set over the middle layers, per shot"""
    R=E.shape[1]; out=[]
    for lag in (0,1,2):
        s=F[:,2]==lag
        if not s.any(): continue
        T=np.arange(first,R-last+1-lag); i,j=F[s,0],F[s,1]; one=(i==j)&(lag==0); u=np.empty((len(E),s.sum()),np.float32)
        for a in range(0,len(E),block):
            e=E[a:a+block]; x=np.zeros((len(e),len(i)),np.int32)
            for t in T: p=e[:,t][:,i]; x+=np.where(one,p,p^e[:,t+lag][:,j])
            u[a:a+block]=x/len(T)
        out.append((np.nonzero(s)[0],u))
    U=np.empty((len(E),len(F)),np.float32)
    for k,u in out: U[:,k]=u
    return U
def stat(U):
    """z and its covariance from per shot means"""
    P=U.mean(0).astype(float); J=1/(1-2*P); C=np.cov(U.T.astype(float))/len(U); return -.5*np.log(1-2*P),C*J[:,None]*J[None]
def design(ci,ch,F):
    """classes of the middle rounds: A[S,k] = how many shifts in time of class k flip S an odd number of times"""
    ix={tuple(map(float,c)):i for i,c in enumerate(ch)}; K=[k for k,c in enumerate(ci) if c[0]=='x' or c[0]==('b',0)]; N=np.zeros((len(ch),len(K)),np.float32); L=int(F[:,2].max())+1; pair={}
    for n,k in enumerate(K):
        el=[(ix.get((float(x),float(y))),int(t)) for x,y,t in ci[k][2]]
        for i,t in el:
            if i is not None: N[i,n]+=1
        for i,t in el:
            for j,u in el:
                if i is None or j is None or (i,t)==(j,u) or not 0<=u-t<L: continue
                pair.setdefault((i,j,u-t),{}); pair[i,j,u-t][n]=pair[i,j,u-t].get(n,0)+1
    A=np.where(((F[:,0]==F[:,1])&(F[:,2]==0))[:,None],N[F[:,0]],N[F[:,0]]+N[F[:,1]])
    for s,(i,j,l) in enumerate(F):
        if not (i==j and l==0):
            for n,c in pair.get((int(i),int(j),int(l)),{}).items(): A[s,n]-=2*c
    return np.array(K),A
def solve(A,y,dz,R,sig,soft=0.):
    """posterior mean of the relative change of every class, and the log evidence"""
    W=A*(y*sig)[None]; G=W@W.T+R+np.diag(np.full(len(dz),1e-14)); c=np.linalg.cholesky(G); v=np.linalg.solve(c,dz); ev=-.5*v@v-np.log(np.diag(c)).sum(); return sig*(W.T@np.linalg.solve(c.T,v)),ev
def update(z,ch,F,new,ref,w,sigs=(.03,.05,.08,.12,.2,.3),jit=.004,floor=.1,log=print):
    """new = stat() of the run at hand, ref = list of stat() of the runs that taught the model, w = their weights. jit: relative error that the linear picture may have"""
    K,A=design(z['ci'],ch,F); p=z['p'][K,0]; y=-.5*np.log(1-2*p); zr=sum(a*s[0] for a,s in zip(w,ref)); same=[s is new for s in ref]; own=sum(a for a,q in zip(w,same) if q)
    R=(1-own)**2*new[1]+sum(a*a*s[1] for a,s,q in zip(w,ref,same) if not q); R=R+np.diag((jit*zr)**2); dz=new[0]-zr; best=max(((solve(A,y,dz,R,s)[1],s) for s in sigs)); f,ev=solve(A,y,dz,R,best[1]); f=np.maximum(1+f,floor)
    fit=A@(y*(f-1)); se=np.sqrt(np.diag(R)); log('  spread sig %.2f, log evidence %.0f against %.0f without change | rms of the change in counting errors: before %.2f, after %.2f | rates change by rms %.3f (weighted by rate)'%(best[1],ev,-.5*dz@np.linalg.solve(R,dz)-.5*np.linalg.slogdet(R)[1],np.sqrt(np.mean((dz/se)**2)),np.sqrt(np.mean(((dz-fit)/se)**2)),np.sqrt((y*(f-1)**2).sum()/y.sum())))
    q=copy.deepcopy(z); fac={}; 
    for k,g in zip(K,f): q['p'][k]=(1-np.exp(-2*(-.5*np.log(1-2*z['p'][k]))*g))/2; fac[(z['ci'][k][1],z['ci'][k][2])]=g
    for k,c in enumerate(z['ci']):
        if c[0]!='x' and c[0]!=('b',0): q['p'][k]=(1-np.exp(-2*(-.5*np.log(1-2*z['p'][k]))*fac.get((c[1],c[2]),1.)))/2
    return q,f,K
