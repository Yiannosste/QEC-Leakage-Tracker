"""How does the cost grow with the size of the code? Uniform circuit noise, no leakage. Plain beam against the factored engine.  scale.py d p rounds shots "eps,tol,K,la,..;.." ref_cut"""
import sys,time,numpy as np,stim,os
from decoder import Decoder; import fb
d,p,r,n=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); c=stim.Circuit.generated('surface_code:rotated_memory_x',distance=d,rounds=r,after_clifford_depolarization=p,before_round_data_depolarization=p,before_measure_flip_probability=p,after_reset_flip_probability=p)
t=time.time(); q=Decoder(c); m=q.m; a=q.rates(); a['mp']=np.asarray(m.mp); D,O=c.compile_detector_sampler(seed=5).sample(n,separate_observables=True); D=D.astype(np.uint8); O=O.ravel(); print(f'd={d} p={p} rounds {r}: {m.nd} detectors, {len(m.mech)} classes, W={m.W}, detection rate {D.mean():.4f}, build {time.time()-t:.0f} s',flush=True)
def plain(K,dc,**k): t=time.process_time(); x=[m.run(D[i:i+50],K=K,dcut=dc,delta=dc/10,flo=1e-3,la=3,blind=True,**a)[:2] for i in range(0,n,50)]; return np.concatenate([y[0] for y in x]),np.concatenate([y[1] for y in x]),(time.process_time()-t)/n/r*1e6
rc=float(sys.argv[6]) if len(sys.argv)>6 else 1e-6; LR,ER,t=plain(10000,rc)
def show(name,l,e,t,x=''):
    ok=e>-1e299; best=(1/(1+np.exp(np.minimum(np.abs(LR),700)))).mean(); soft=(1/(1+np.exp(np.clip(np.where(l>0,LR,-LR),-700,700)))).mean(); print('  %-30s %7.1f us per round | extra failures %.4f %% on top of %.4f %% (labels %.3f %%) | log evidence %.4f, worst %.1f | dead %d %s'%(name,t,100*(soft-best),100*best,100*((l>0)!=O).mean(),(e-ER)[ok].mean(),(e-ER)[ok].min(),(~ok).sum(),x),flush=True)
show('plain K 10000 cut %.0e'%rc,LR,ER,t)
for K,dc in ((1000,1e-2),(1000,1e-3),(1000,1e-4)): show('plain K %d cut %.0e'%(K,dc),*plain(K,dc))
for q_ in [tuple(float(v) for v in q_.split(',')) for q_ in sys.argv[5].split(';') if q_]: t=time.process_time(); l,e,w,st=fb.run(m,D,a['mp'],q_[0],q_[1],int(q_[2]),int(q_[3]),*q_[4:]); t=(time.process_time()-t)/n/r*1e6; show('islands '+' '.join('%g'%v for v in q_),l,e,t,'| '+' '.join('%.1f'%v for v in st[:3]/n/r)+' stories %.1f most %d'%(st[4]/max(st[3],1),st[5]))
