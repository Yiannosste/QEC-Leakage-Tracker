"""Paired score of the Google 72Q test (gtest/*.npz, written once by gpipe.py) against the decoder outputs that Google published for the same shots.
gscore.py [folder] [first shot] [shots] [out.json]"""
import os; os.environ.setdefault('SIDE','1')
import sys,json,numpy as np; from ev72 import *; from scipy.stats import binomtest
FD=sys.argv[1] if len(sys.argv)>1 else 'gtest'; LO=int(sys.argv[2]) if len(sys.argv)>2 else 25000; N=int(sys.argv[3]) if len(sys.argv)>3 else 10000; OUT=sys.argv[4] if len(sys.argv)>4 else 'google72_test.json'
OURS={'leak_ev':'leak tracking, no labels (main)','blind_ev':'same decoder without leak tracking, no labels','leak_lab':'leak tracking, labels','blind_lab':'without leak tracking, labels','leak_free':'leak tracking, no labels, raw bits allowed','blind_free':'without leak tracking, no labels, raw bits allowed','leak_on3':'leak tracking, no labels, online (looks 3 rounds ahead)'}
P3=['d3_at_q3_5','d3_at_q5_3','d3_at_q5_5','d3_at_q5_7','d3_at_q7_5']; P5_=['d5_at_q5_5']
def fails(S,p,b,k):
    """failures (bool) per round count for one decoder"""
    if k in DECS: return {r:pred(S,p,b,r,DECS[k],LO,LO+N)!=lab(S,p,b,r) for r in RSG}
    f=f'{FD}/{S}_{p}_{b}_{k}.npz'
    if not os.path.exists(f): return None
    z=np.load(f); return {r:(z[f'llr{r}'][:N]>0)!=lab(S,p,b,r) for r in RSG}
_L={}
def lab(S,p,b,r):
    if (S,p,b,r) not in _L: _L[S,p,b,r]=shots(S,p,b,r,LO,LO+N)[1]
    return _L[S,p,b,r]
def eps(P,n):
    """logical error per round from a weighted straight line through log(1-2P)"""
    r=np.array(RSG,float); P=np.clip(P,.5/n,.4999); F=1-2*P; w=F**2*n/(4*P*(1-P)); y=np.log(F); X=np.stack([np.ones_like(r),r],1); c=np.linalg.solve(X.T@(w[:,None]*X),X.T@(w*y)); return (1-np.exp(c[1]))/2
def cmpr(a,b,seed=0,B=2000):
    """a, b: failures as 0/1 arrays over the same shots. relative change of a against b, exact McNemar, bootstrap 95 % interval"""
    x=int((a&~b).sum()); y=int((b&~a).sum()); z=int((a&b).sum()); rng=np.random.default_rng(seed); n=len(a); q=rng.multinomial(n,[x/n,y/n,z/n,1-(x+y+z)/n],B); rel=(q[:,0]+q[:,2])/np.maximum(q[:,1]+q[:,2],1)-1
    return dict(ours=x+z,theirs=y+z,only_ours=x,only_theirs=y,change=round((x+z)/(y+z)-1,4),ci=[round(float(v),4) for v in np.quantile(rel,[.025,.975])],p=float(binomtest(x,x+y,.5).pvalue) if x+y else 1.)
if __name__=='__main__':
    res=dict(shots=[LO,LO+N],rounds=RSG,groups={})
    for S in ('sample_11','sample_07'):
        for g,ps in (('d3',P3),('d5',P5_)):
            F={}; 
            for k in list(DECS)+list(OURS):
                v={(p,b):fails(S,p,b,k) for p in ps for b in 'XZ'}
                if all(x is not None for x in v.values()): F[k]=v
            if not any(k in F for k in OURS): continue
            tot={k:int(sum(x.sum() for d in v.values() for x in d.values())) for k,v in F.items()}; flat={k:np.concatenate([x for d in v.values() for x in d.values()]) for k,v in F.items()}; best=min((k for k in DECS),key=lambda k:tot[k])
            o=dict(n=len(next(iter(flat.values()))),failures=tot,best_google=best,per_round={k:{r:int(sum(d[r].sum() for d in v.values())) for r in RSG} for k,v in F.items()},per_patch={k:{f'{p}_{b}':int(sum(x.sum() for x in d.values())) for (p,b),d in v.items()} for k,v in F.items()})
            o['eps']={k:round(float(np.mean([eps(np.array([d[r].mean() for r in RSG]),N) for d in v.values()])),6) for k,v in F.items()}
            o['paired']={}
            for k in OURS:
                if k in F: o['paired'][f'{k} vs {best}']=cmpr(flat[k],flat[best])
            for a,b in (('leak_ev','blind_ev'),('leak_lab','blind_lab'),('leak_lab','leak_ev'),('leak_free','leak_ev'),('leak_on3','leak_ev')):
                if a in F and b in F: o['paired'][f'{a} vs {b}']=cmpr(flat[a],flat[b])
            res['groups'][f'{S}_{g}']=o; print('\n',S,g,'shots',o['n'],'best Google',best)
            for k in F: print('  %-11s %6d  eps %.5f  %s'%(k,tot[k],o['eps'][k],' '.join('%d'%o['per_round'][k][r] for r in RSG)))
            for k,v in o['paired'].items(): print('  ',k,v)
    G=res['groups']; res['lambda']={}
    for S in ('sample_11','sample_07'):
        if S+'_d3' in G and S+'_d5' in G: res['lambda'][S]={k:round(G[S+'_d3']['eps'][k]/G[S+'_d5']['eps'][k],3) for k in G[S+'_d5']['eps'] if k in G[S+'_d3']['eps']}
    print('\nLambda (eps d3 / eps d5)',json.dumps(res['lambda'])); json.dump(res,open(OUT,'w'),indent=1)
