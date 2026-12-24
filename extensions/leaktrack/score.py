"""Score the frozen decoder ONCE on the 27 shared simulated test sets (same shots as the older baselines)."""
import sys,os,json,time,numpy as np
from model import *
from leaky_sampler import LeakySampler, memory_circuit
SETS=[(d,T,pL) for d in (3,5,7) for T in (10,20,50) for pL in (0,1e-3,2e-3)]
CFG=json.load(open('frozen.json')); thr=int(sys.argv[1])
os.makedirs('test',exist_ok=True)
for i in map(int,sys.argv[2:]):
    d,T,pL=SETS[i]; f=f'test/set{i}.npz'
    if os.path.exists(f): continue
    n={3:20000,5:10000,7:{10:6000,20:4000,50:2000}[T]}[d]
    S=LeakySampler(memory_circuit(d,T,3e-3)); D,O,_=S.sample(20000,pL,10.,seed=2*10**6+i,legacy=True); D,O=D[:n],np.asarray(O).reshape(20000,-1)[:n,0]
    dec=Decoder(S,1e-3,10.); t=time.time(); l,e=dec.decode(D,threads=thr,**CFG[str(d)]); dt=time.time()-t
    lb=None
    if d==7 or d==5: lb,_=dec.decode(D,threads=thr,K=CFG[str(d)]['K'],pL=0.)
    np.savez(f,llr=l,ev=e,obs=O,blind=lb if lb is not None else np.zeros(0),dt=dt)
    print(i,d,T,pL,'n',n,'fails',((l>0)!=O).sum(),'blind',None if lb is None else ((lb>0)!=O).sum(),f'{dt*thr/n*1e3:.0f} ms/shot-core',flush=True)
