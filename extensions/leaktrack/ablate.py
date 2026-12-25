"""Dev-seed ablations: (a) blind decoder whose DEM already contains the average leakage noise, (b) wrong leakage model."""
import sys,time,copy,numpy as np
from model import *
from leaky_sampler import LeakySampler, memory_circuit
class Avg(Decoder):
    """same blind DP, but every leak kick is added as an independent error with its average probability"""
    def _finish(s,mech,piv,birth,lay,grp):
        P={(tuple(m[0]),m[1]):m[2] for m in mech}; nd=s.nd; occ=0.; pL,tau=s.avg; R=s.R; pi=[]
        for r in range(R): occ=occ*(1-1/tau)+(1-occ)*pL; pi.append(occ)
        for (q,r),vs in grp.items():
            for v in vs:
                D=tuple(d for d in range(nd) if v>>d&1); o=v>>nd&1
                if not D: continue
                p=pi[r]/2; a=P.get((D,o),0.); P[(D,o)]=a*(1-p)+p*(1-a)
        mech=sorted([(list(k[0]),k[1],p) for k,p in P.items()],key=lambda m:m[0][0]); super()._finish(mech,piv,birth,lay,grp)
def run(d,T,n,thr):
    S=LeakySampler(memory_circuit(d,T,3e-3)); dec=Decoder(S,1e-3,10.); Avg.avg=(2e-3,10.); av=Avg(S,1e-3,10.)
    D,O,_=S.sample(n,2e-3,10.,seed=6660000+d*100+T); O=O[:,0]; F=lambda l:(l>0)!=O
    a=F(dec.decode(D,threads=thr,K=300,alpha=.3)[0]); b=F(dec.decode(D,threads=thr,K=300,pL=0.)[0]); c=F(av.decode(D,threads=thr,K=1000,pL=0.)[0])
    print(f'd{d} T{T} n{n}: tracking {a.sum()}  blind {b.sum()}  blind + average leakage in DEM {c.sum()} (paired: only tracking wrong {(a&~c).sum()}, only average wrong {(c&~a).sum()})',flush=True)
    for tau in (3.,30.):
        D,O,_=S.sample(n,2e-3 if tau==3 else 7e-4,tau,seed=6670000+d*100+T+int(tau)); O=O[:,0]
        a=F(dec.decode(D,threads=thr,K=300,alpha=.3)[0]); b=F(dec.decode(D,threads=thr,K=300,pL=0.)[0]); a2=F(dec.decode(D,threads=thr,K=300,alpha=.3,pL=2e-3 if tau==3 else 7e-4,tau=tau)[0])
        print(f'   true tau {tau}: assumed 10 -> {a.sum()}, assumed right -> {a2.sum()}, blind {b.sum()}',flush=True)
run(int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
