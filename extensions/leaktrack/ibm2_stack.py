"""VoteNet, StreamNet and their stack on ibm_miami stability, written in the same form as the leak decoder's answers. The stack is a logistic regression on the validation shots, as in code/benchmark.py.
ibm2_stack.py val netdir outdir | test netdir outdir net_test.npz       On validation the stack is scored by two halves, each fitted on the other."""
import sys; import ibm2; from ibm2 import *; from scipy.optimize import minimize
part_,nd,out=sys.argv[1:4]; ibm2.ALLOW_TEST=part_=='test'; T=np.load(sys.argv[4]) if part_=='test' else None
fit=lambda l,y:minimize(lambda w:np.logaddexp(0,-np.where(y,1,-1)*(l@w[:-1]+w[-1])).mean(),[1.,1.,0.],method='BFGS').x
for g in [g for g in G if isstab(g) and os.path.exists(f'{nd}/{g}_vote_val.npz')]:
    V={n:np.load(f'{nd}/{g}_{n}_val.npz') for n in ('stream','vote')}; rs=[r for r in rounds(g) if r>=1]; cat=lambda f:np.concatenate([f(r) for r in rs]); cl=lambda x:np.clip(x.astype(float),-30,30); S=lambda f:cl(np.stack([cat(lambda r:f(n,r)) for n in ('stream','vote')],1))
    y=cat(lambda r:data_of(g,r,'val')[1]); l=S(lambda n,r:V[n][f'l{r}'])
    if part_=='val': a=np.arange(len(y))%2==0; s=np.empty(len(y)); [s.__setitem__(~h,l[~h]@(w:=fit(l[h],y[h]))[:-1]+w[-1]) for h in (a,~a)]; get=lambda n,r:V[n][f'l{r}']
    else: w=fit(l,y); get=lambda n,r:T[f'{g}|{r}|{n}']; s=S(get)@w[:-1]+w[-1]
    Y={r:data_of(g,r,part_)[1] for r in rs}; ends=np.cumsum([0]+[len(Y[r]) for r in rs]); L={'stream':{r:get('stream',r) for r in rs},'vote':{r:get('vote',r) for r in rs},'stack':{r:s[a:b] for r,a,b in zip(rs,ends,ends[1:])}}
    for n,d in L.items():
        f=f'{out}/{part_}_{g}_{n}.npz'; assert part_=='val' or not os.path.exists(f),'already scored'
        W={r:(d[r]>0)!=Y[r] for r in rs}; np.savez_compressed(f,**{f'w{r}':W[r] for r in rs},**{f'l{r}':d[r].astype(np.float32) for r in rs}); print(part_,g,n,sum(int(x.sum()) for x in W.values()),{r:int(W[r].sum()) for r in rs},flush=True)
