import sys, numpy as np, torch
from common import load_run, part_indices, OUT
def fit(L,y):
    X=torch.tensor(L,dtype=torch.float64); t=torch.tensor(y,dtype=torch.float64)
    w=torch.zeros(X.shape[1],dtype=torch.float64,requires_grad=True); b=torch.zeros(1,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([w,b],max_iter=200)
    def cl():
        opt.zero_grad(); l=torch.nn.functional.binary_cross_entropy_with_logits(X@w+b,t); l.backward(); return l
    opt.step(cl); return w.detach().numpy(), b.item()
run=sys.argv[1]; names=sys.argv[2:]
dets,obs,_=load_run(run); va=part_indices(dets,'val')
lg={n:np.clip(np.load(f"{OUT}/{run}/{n}_logit.npy")[va],-30,30) for n in names}
y=obs[va]
for n in names: print(n, ((lg[n]>0)!=y).sum())
rng=np.random.default_rng(0); 
def cv(combo, reps=5):
    errs=[]
    for r in range(reps):
        f=rng.permutation(len(y))%2; e=0
        for k in (0,1):
            L=np.stack([lg[n] for n in combo],1); w,b=fit(L[f!=k],y[f!=k]); e+=(((L[f==k]@w+b)>0)!=y[f==k]).sum()
        errs.append(e)
    return np.mean(errs)
import itertools
for k in range(2,len(names)+1):
    for c in itertools.combinations(names,k): print('+'.join(c), cv(c))
