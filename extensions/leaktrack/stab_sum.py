"""Table of the stability runs. stab_sum.py val|test out.json   Paired with GNN-RNN, VoteNet and StreamNet, whose answers per shot are computed again with their released models (code/eval_gnnrnn.py, code/predict_votenet.py)"""
import sys,os,json,numpy as np; sys.path.insert(0,'../code'); from scipy.stats import binomtest
from common import RUNS,load_run,part_indices
part,out=sys.argv[1:3]; WK=os.environ.get('REF_OUT','../work'); W={}; L={}
def stack(l,y): # the project's VoteNet + StreamNet stack: logistic regression on val, as in code/benchmark.py
    from scipy.optimize import minimize
    f=lambda w:np.logaddexp(0,-np.where(y,1,-1)*(l@w[:-1]+w[-1])).mean(); return minimize(f,[1.]*l.shape[1]+[0.],method='BFGS').x
for r in RUNS:
    D,O,_=load_run(r); ix=part_indices(D,part); va=part_indices(D,'val'); N={n:np.load(f'{WK}/{r}/{n}_logit.npy') for n in ('gnn','vote_v1','stream_s1') if os.path.exists(f'{WK}/{r}/{n}_logit.npy')}
    for n,l in N.items(): W[r,n]=(l[ix]>0)!=O[ix]
    s=lambda i:np.clip(np.stack([N['stream_s1'][i],N['vote_v1'][i]],1).astype(float),-30,30); w=stack(s(va),O[va]); W[r,'stack']=((s(ix)@w[:-1]+w[-1])>0)!=O[ix]
    for v in ('lab','v1','blind'):
        f=f'stab/{part}/{r}_{v}.npz'
        if os.path.exists(f): W[r,v]=np.load(f)['wrong']; assert len(W[r,v])==len(ix)
VS=[v for v in ('lab','blind','v1','gnn','vote_v1','stream_s1','stack') if (RUNS[0],v) in W]; R=dict(part=part,counts={r:{v:int(W[r,v].sum()) for v in VS if (r,v) in W} for r in RUNS},pairs={})
print('run            '+' '.join('%9s'%v for v in VS)); [print('%-15s'%r+' '.join('%9s'%c.get(v,'-') for v in VS)) for r,c in R['counts'].items()]
print('%-15s'%'all'+' '.join('%9d'%sum(c.get(v,0) for c in R['counts'].values()) for v in VS)); rng=np.random.default_rng(0)
for g,rs in (('all',RUNS),('base',RUNS[:5]),('rotated',RUNS[5:])):
    for a,b in (('lab','gnn'),('lab','stack'),('lab','vote_v1'),('lab','blind'),('blind','gnn'),('v1','gnn'),('lab','v1')):
        if not all((r,v) in W for r in rs for v in (a,b)): continue
        x=y=n1=n2=win=0; bx=np.zeros(4000); by=np.zeros(4000)
        for r in rs:
            u,v=W[r,a],W[r,b]; n=len(u); c=[int((u&v).sum()),int((u&~v).sum()),int((~u&v).sum())]; x+=c[0]+c[1]; y+=c[0]+c[2]; n1+=c[1]; n2+=c[2]; win+=c[1]<c[2]; q=rng.multinomial(n,[c[0]/n,c[1]/n,c[2]/n,1-sum(c)/n],4000); bx+=q[:,0]+q[:,1]; by+=q[:,0]+q[:,2]
        ci=np.percentile(bx/by-1,[2.5,97.5]); d=dict(a=x,b=y,only_a=n1,only_b=n2,change=x/y-1,ci=[float(t) for t in ci],p=float(binomtest(n1,n1+n2).pvalue),runs_won=win,runs=len(rs)); R['pairs'][f'{g}: {a} vs {b}']=d
        print('%-8s %s vs %s: %d vs %d  %+.1f %% [%.1f, %.1f] p %.1e  wins %d/%d'%(g,a,b,x,y,100*d['change'],100*ci[0],100*ci[1],d['p'],win,len(rs)))
json.dump(R,open(out,'w'),indent=1)
