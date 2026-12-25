"""Same frozen settings as score.py, run with the faster code (guide=0, sched=0 reproduces the first version: 0 different decisions in 810 dev shots)."""
import sys,os,json,time,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from lt2 import LT
from leaky_sampler import LeakySampler, memory_circuit
SETS=[(d,T,pL) for d in (3,5,7) for T in (10,20,50) for pL in (0,1e-3,2e-3)]
CFG=json.load(open('frozen.json')); thr=int(sys.argv[1])
for i in map(int,sys.argv[2:]):
    d,T,pL=SETS[i]; f=f'test/set{i}.npz'
    if os.path.exists(f): continue
    n={3:20000,5:10000,7:{10:6000,20:4000,50:2000}[T]}[d]; c=memory_circuit(d,T,3e-3)
    S=LeakySampler(c); D,O,_=S.sample(20000,pL,10.,seed=2*10**6+i,legacy=True); D,O=D[:n],np.asarray(O).reshape(20000,-1)[:n,0]
    dec=LT.from_circuit(c,pL=1e-3,tau=10.,compat=True); t=time.time(); l,e=dec.decode(D,threads=thr,guide=0,sched=0,**CFG[str(d)]); dt=time.time()-t
    lb,_=dec.decode(D,threads=thr,K=CFG[str(d)]['K'],pL=0.,guide=0,sched=0)
    np.savez(f,llr=l,ev=e,obs=O,blind=lb,dt=dt,code=2)
    print(i,d,T,pL,'n',n,'fails',((l>0)!=O).sum(),'blind',((lb>0)!=O).sum(),f'{dt*thr/n*1e3:.0f} ms/shot-core (fast code)',flush=True)
