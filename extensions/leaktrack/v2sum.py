import sys,glob,numpy as np
from scipy.stats import binomtest
S,b,n=sys.argv[1],sys.argv[2],sys.argv[3]; names=sys.argv[4:]; R=[5,10,15,20,25,30,35,40,45,50]
def ld(k,r):
    try: return np.load(f'innov/val/{S}_{b}_{k}_r{r}_{n}.npz')
    except Exception: return None
for k in names:
    rs=[r for r in R if all(ld(x,r) is not None for x in (k,names[0]))]
    if not rs: continue
    a=np.concatenate([ld(names[0],r)['w'] for r in rs]); c=np.concatenate([ld(k,r)['w'] for r in rs]); x,y=int((a&~c).sum()),int((~a&c).sum()); de=np.concatenate([ld(k,r)['e']-ld(names[0],r)['e'] for r in rs]); print('%-8s rounds %s failures %d (%s %d, %+.1f %%) fixed %d broken %d p %.2g | evidence %+.3f +- %.3f'%(k,rs,c.sum(),names[0],a.sum(),100*(c.sum()/a.sum()-1),x,y,binomtest(x,x+y).pvalue if x+y else 1,de.mean(),de.std()/np.sqrt(len(de))))
