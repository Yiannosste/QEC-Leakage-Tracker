import sys,time,json,numpy as np
from lt2 import LT
from leaky_sampler import LeakySampler, memory_circuit
import pickle,os
def setup(d,T,pL,n,seed=880000,tau=10.):
    c=memory_circuit(d,T,3e-3); S=LeakySampler(c); D,O,_=S.sample(n,pL,tau,seed=seed+d*100+T+int(pL*1e5)); f=f'cache_d{d}_T{T}.pkl'
    if os.path.exists(f): b=pickle.load(open(f,'rb'))
    else:
        b=LT.from_circuit(c); L=b.L; b.L=None; pickle.dump(b,open(f,'wb'))
    from lt2 import lib; b.L=lib(); return b,D,O[:,0]
def show(b,D,O,T,nm,k,ref=None,thr=1):
    t=time.time(); l,e=b.decode(D,threads=thr,**k); dt=time.time()-t; f=(l>0)!=O; pr=1/(1+np.exp(np.abs(l)))
    print(f'{nm:42s} fails {f.sum():4d} exp {pr.sum():6.1f} ev {np.maximum(e,-1e3).mean():9.4f}'+(f' d_ev {np.maximum(e,-1e3).mean()-ref[1]:+.4f} diff {((l>0)!=ref[0]).sum():3d}' if ref else '')+f'  {dt*thr/len(D)/T*1e6:7.1f} us/round',flush=True); return (l>0,np.maximum(e,-1e3).mean())
if __name__=='__main__':
    d,T,pL,n=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); b,D,O=setup(d,T,pL,n); print(f'd{d} T{T} pL{pL} n{n} F{b.F} W{b.W} width {b.width}/{b.mean_width:.1f}')
    r=show(b,D,O,T,'ref K3000 a.5',dict(K=3000,alpha=.5))
    for K in map(int,sys.argv[5].split(',')):
        for nm,k in (('old g0 a.3',dict(guide=0,alpha=.3,sched=0)),('sched0 a.3 .5',dict(alpha=.3,alpha2=.5,sched=0)),('a.3 .5',dict(alpha=.3,alpha2=.5)),('a.5 1',dict(alpha=.5)),('a.5 1 kappa.1',dict(alpha=.5,kappa=.1)),('a.5 1 kappa.3',dict(alpha=.5,kappa=.3)),('a.5 1 dcut1e-4',dict(alpha=.5,dcut=1e-4)),('a.5 1 dcut1e-4 d1e-5',dict(alpha=.5,dcut=1e-4,delta=1e-5)),('a.5 1 dcut1e-3 d1e-4',dict(alpha=.5,dcut=1e-3,delta=1e-4))):
            show(b,D,O,T,f'K{K} '+nm,dict(K=K,**k),r)
