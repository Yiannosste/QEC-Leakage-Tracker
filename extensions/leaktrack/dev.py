import sys,time,numpy as np
from model import *
from leaky_sampler import LeakySampler, memory_circuit
d,T,pL,n,K,la,dl=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),float(sys.argv[7]); al=float(sys.argv[8]); order='x'
S=LeakySampler(memory_circuit(d,T,3e-3)); D,O,L=S.sample(n,pL,10.,seed=900000+d*100+T); O=O[:,0]
dec=Decoder(S,1e-3,10.,order=order); t=time.time(); l,e=dec.decode(D,K=K,la=la,delta=dl,threads=1,alpha=al); dt=time.time()-t
pr=1/(1+np.exp(np.abs(l))); print(f'd{d} T{T} pL{pL} K{K} la{la} dl{dl} al{al}: fails {((l>0)!=O).sum()} expected {pr.sum():.1f} ev {np.maximum(e,-1e4).mean():.3f} dead {(e<-1e299).sum()} {dt/n*1e3:.0f} ms/shot',flush=True)
