"""Second scoring of the 27 simulated test sets with the final decoder (settings in FROZEN_sim2.json, written before). Same shots as run1/score.py. score3.py threads set set ..."""
import sys,os,json,time,pickle,copy,numpy as np
from lt3 import LT3; from lt5 import LT5; from cascade import *; from leaky_sampler import LeakySampler, memory_circuit
SETS=[(d,T,pL) for d in (3,5,7) for T in (10,20,50) for pL in (0,1e-3,2e-3)]; C=json.load(open('FROZEN_sim2.json')); lv=[tuple(x) for x in C['levels']]; os.makedirs('sim2',exist_ok=True)
for i in map(int,sys.argv[2:]):
    d,T,pL=SETS[i]; g=f'sim2/set{i}.npz'
    if os.path.exists(g): continue
    n={3:20000,5:10000,7:{10:6000,20:4000,50:2000}[T]}[d]; c=memory_circuit(d,T,3e-3); D,O,_=LeakySampler(c).sample(20000,pL,10.,seed=2*10**6+i,legacy=True); D,O=D[:n],np.asarray(O).reshape(20000,-1)[:n,0].astype(bool)
    f=f'cache3_d{d}_T{T}.pkl'
    if os.path.exists(f): b=pickle.load(open(f,'rb'))
    else: b=LT3.from_circuit(c,pL=1e-3,tau=10.).prep(); pickle.dump(b,open(f,'wb'))
    x=copy.copy(b); x.__class__=LT5; m=as6(x.prep5()); R={}
    for nm,bl in (('llr',False),('blind',True)): t=time.time(); l,e,u=cascade(m,D,None,{},bl,levels=lv,flo=C['floor']); R[nm]=l; R['t_'+nm]=time.time()-t
    old=np.load(f'run1/test/set{i}.npz'); assert (old['obs'].astype(bool)==O).all(); np.savez_compressed(g,obs=O,**R)
    F=lambda v:int(((v>0)!=O).sum()); print(i,'d',d,'T',T,'pL',pL,'shots',n,'first version',F(old['llr']),'final',F(R['llr']),'| no tracking, first',F(old['blind']),'final',F(R['blind']),'| %.2f ms per round'%(R['t_llr']/n/T*1e3),flush=True)
