import os,sys,time,json,numpy as np
os.environ.setdefault('WILLOW_ROOT','google_105Q_surface_code_d3_d5_d7')
from model import *
import willow_io as W
from leaky_sampler import LeakySampler
PR="correlated_matching_decoder_with_rl_optimized_prior"
patch,basis,r,n,K=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); thr=int(sys.argv[6]) if len(sys.argv)>6 else 1
e=[e for e in W.experiments(cycles=r) if e['patch']==patch and e['basis']==basis][0]
ci,cn,D,O=W.load(e['path']); sl=slice(2000,2000+n); D,O=D[sl],O[sl]; _,dem=W.google(e['path'],PR)
S=LeakySampler(cn); dec=Decoder(S,5e-4,2.,dem=dem); out=dict(patch=patch,basis=basis,r=r,n=n,K=K,width=dec.width)
for k in W.PATHWAYS:
    if 'rl' in k: out[k.split('_')[0]]=int((W.google(e['path'],k)[0][sl]!=O).sum())
for nm,k in (('blind',dict(pL=0.)),('pL2e-4_tau2',dict(pL=2e-4,tau=2.,alpha=.3)),('pL1e-3_tau2',dict(pL=1e-3,tau=2.,alpha=.3))):
    t=time.time(); l,ev=dec.decode(D,K=K,threads=thr,**k); out[nm]=int(((l>0)!=O).sum()); out[nm+'_ev']=round(float(ev.mean()),3); out[nm+'_ms']=round((time.time()-t)/n*1e3*thr)
print(json.dumps(out),flush=True)
