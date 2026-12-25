"""One-time test on ibm_boston (2026-06-01 patches, shots 2048..4095). Label-free fits on shots 0..2047 (fitall.py), cascade decode with the balanced beam.
usage: btest.py d3|d5 part parts"""
import sys,os,time; from bl import *; from cascade import *; import copy; LV=[(1e-3,1000,3.),(1e-4,1000,0.)]
from lt5 import LT5
D_,part,parts=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); os.makedirs('btest',exist_ok=True); RT=[4,6,8,12,16,20,30]
def wrap(m): 
    m=copy.copy(m); m.__class__=LT5; return as6(m.prep5())
jobs=[(p,b,m) for p in sorted(os.listdir(f'{ROOT}/{SET}')) if p.startswith(D_+'_') for b in 'ZX' for m in ('leak','blind')]
for p,b,mode in [j for i,j in enumerate(jobs) if i%parts==part]:
    f=f'btest/{p}_{b}_{mode}.npz'; g=f'bfit/{p}_{b}_{mode}.npz'
    if os.path.exists(f) or not os.path.exists(g): continue
    M={r:model(p,b,r) for r in [1,2]+RT}; pr=Params(M); assert np.allclose(pr.p0,np.load(g)['p0']); pr.load(g); out={}; t=time.time(); ns=0
    for r in RT:
        m6=wrap(M[r]); a=pr.args(M[r],r)
        for s in (('0','1') if b=='Z' else ('plus','minus')):
            X,O,meta=shots(p,s,r); X,O=X[NCAL:],O[NCAL:]; l,e,u=cascade(m6,X,None,a,mode!='leak',levels=LV); out[f'llr_{s}_{r}']=l.astype(np.float32); out[f'ev_{s}_{r}']=e.astype(np.float32); out[f'lab_{s}_{r}']=O; out[f'pub_{s}_{r}']=np.array([meta['published'][1],meta['mwpm_errors'],meta['shots']]); ns+=len(X)*r
    np.savez_compressed(f,**out); print('scored',f,round(time.time()-t),'s','%.0f us/round'%((time.time()-t)/ns*1e6),flush=True)
