"""frozen fit settings for ibm_boston. usage: fitall.py d3|d5 part parts"""
import sys,os
from bem import *
D,part,parts=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); CF={'d3':dict(nit=12,nb=256,dcut=1e-3,delta=1e-4),'d5':dict(nit=10,nb=96,dcut=3e-3,delta=3e-4)}[D]
jobs=[(p,b,m) for p in sorted(os.listdir(f'{ROOT}/{SET}')) if p.startswith(D+'_') for b in 'ZX' for m in ('leak','blind')]
for p,b,m in [j for i,j in enumerate(jobs) if (i//2)%parts==part]:
    f=f'bfit/{p}_{b}_{m}.npz'
    if os.path.exists(f): continue
    pr,M=fit(p,b,m,NT=NCAL,tag='final',**CF); pr.save(f)
