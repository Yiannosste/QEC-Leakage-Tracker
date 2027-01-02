import sys,time,numpy as np
from model import *
from leaky_sampler import LeakySampler, memory_circuit
d,T,n=map(int,sys.argv[1:4]); S=LeakySampler(memory_circuit(d,T,3e-3)); D,O,_=S.sample(n,2e-3,10.,seed=5550000+d); O=O[:,0]; dec=Decoder(S,1e-3,10.)
base=None
for nm,k in (('offline',dict(K=300,la=3,alpha=.3)),('online3',dict(K=300,la=1,alpha=.3,lag=2)),('online3 K100',dict(K=100,la=1,alpha=.3,lag=2)),('online3 K30',dict(K=30,la=1,alpha=.3,lag=2)),('online3 K10',dict(K=10,la=1,alpha=.3,lag=2))):
    t=time.time(); l,e=dec.decode(D,threads=1,**k); dt=time.time()-t; f=(l>0)!=O; base=f if base is None else base
    print(f'd{d} {nm}: fails {f.sum()}/{n} (only here {(f&~base).sum()}, only offline {(base&~f).sum()}) {dt/n/T*1e3:.2f} ms/round',flush=True)
