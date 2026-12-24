import numpy as np, sys
from model import *
from leaky_sampler import LeakySampler, memory_circuit
S=LeakySampler(memory_circuit(3,10,3e-3)); D,O,L=S.sample(12000,2e-3,10.,seed=4242); O=O[:,0]
dec=Decoder(S,2e-3,10.)
# 1 independent exact ML (Walsh-Hadamard sweep in numpy) for the blind model
def wh(dem,dets):
    from collections import defaultdict
    ms=[(k[0],k[1],p) for k,p in dem_mechs(dem).items() if k[0]]; bf=defaultdict(list)
    for m in ms: bf[m[0][0]].append(m)
    H=np.ones((len(dets),2)); op=[]
    for d in range(dem.num_detectors):
        for D_,_,_ in bf[d]:
            for x in D_:
                if x not in op: op.append(x); H=np.concatenate([H,H],1)
        idx=np.arange(H.shape[1])
        for D_,o,p in bf[d]:
            m=(1 if o else 0)|sum(1<<(1+op.index(x)) for x in D_); par=np.array([bin(v).count('1')&1 for v in (idx&m)]); H=H*np.where(par,1-2*p,1.)
        c=1+op.index(d); V=H.reshape(len(dets),-1,2,1<<c); s=(1-2.*dets[:,d])[:,None,None]
        H=.5*(V[:,:,0]+s*V[:,:,1]).reshape(len(dets),-1); H/=np.abs(H[:,:1]); op.remove(d)
    return np.log((H[:,0]-H[:,1])/(H[:,0]+H[:,1]))
a=wh(S.circuit.detector_error_model(),D[:300]); b,_=dec.decode(D[:300],K=20000,delta=1e-13,pL=0.)
print('blind vs independent exact ML: max |dLLR|',np.abs(a-b).max(),'decisions equal',((a>0)==(b>0)).all())
l,e=dec.decode(D,K=1000)
pr=1/(1+np.exp(np.abs(l))); f=(l>0)!=O
print('fails',f.sum(),'expected from own confidence',pr.sum().round(1))
for lo,hi in ((0,.01),(.01,.05),(.05,.2),(.2,.35),(.35,.5)):
    m=(pr>=lo)&(pr<hi); print(f'  conf bin {lo}-{hi}: n {m.sum()} predicted {pr[m].mean():.4f} seen {f[m].mean():.4f}')
lb,eb=dec.decode(D,K=1000,pL=0.); prb=1/(1+np.exp(np.abs(lb))); print('blind fails',((lb>0)!=O).sum(),'expected',prb.sum().round(1))
for pL,tau in ((2e-4,10),(1e-3,10),(5e-3,10),(2e-2,10),(2e-3,3),(2e-3,30)): l,_=dec.decode(D,K=300,pL=pL,tau=float(tau)); print('assumed',pL,tau,'fails',((l>0)!=O).sum(),flush=True)
D,O,L=S.sample(12000,0,10.,seed=4243); O=O[:,0]
for pL in (0.,2e-4,1e-3,2e-3): l,_=dec.decode(D,K=300,pL=pL); print('NO leakage, assumed',pL,'fails',((l>0)!=O).sum(),flush=True)
