"""Google Sycamore 2022 through the same pipeline as Google 72Q (gpipe.py, gev.py), detection events only.
S = syc_even: fit on the even shots, test on the odd ones. S = syc_odd: the other way round. Inside the fit half: shots 0..19999 fit, 20000..24999 validation, both in the reordered numbering of syc.py.
sycpipe.py d3|d5 free|lab|test part parts     sycpipe.py val file.pkl ..."""
import os; os.environ['SIDE']='0'
import sys,json,time,pickle,numpy as np,stim,syc,g72; from lt5 import LT5
EX=os.environ.get('SYC_CIRCUITS','syc_circuits')
def path(S,patch,b,r):
    d=f'{EX}/{patch}/{b}/r{r:02d}'; f=d+'/circuit_noisy_si1000.stim'   # same file name as in the 72Q set, but these are Sycamore's own circuits with their published noise
    if not os.path.exists(f): os.makedirs(d,exist_ok=True); syc.circuit(patch,b,r).to_file(f)
    return d
fold=lambda S:S.split('_')[1]
g72.path=path; g72.RSG=list(syc.RSY); g72.shots=lambda S,patch,b,r,lo=0,hi=25000:syc.shots(fold(S),patch,b,r,lo,hi); g72.model=lambda S,patch,b,r:syc.model(patch,b,r); _G={}
def pred(S,patch,b,r,dec,lo=0,hi=25000):
    if (patch,b,r) not in _G: _G[patch,b,r]=syc.google(patch,b,r)
    return _G[patch,b,r][dec][syc.order(fold(S))[lo:hi]]
g72.pred=pred; import ev72; ev72.DECS={'tn':'tensor_network_contraction','bm':'belief_matching','cm':'correlated_matching','pm':'pymatching'}
import s72; _i=s72.P5.__init__; s72.P5.__init__=lambda s,models,side=None:_i(s,models,False)
s72.SIDE=False; s72.model5=lambda S,patch,b,r:syc.model(patch,b,r); s72.data=lambda S,patch,b,r,lo=0,hi=25000:(*syc.shots(fold(S),patch,b,r,lo,hi),np.zeros((hi-lo,1),np.uint8))
import gev; from gev import *
assert RSG==list(range(1,26,2)) and gpipe.RSG==RSG and gpipe.data is s72.data and gpipe.pairs.model5 is s72.model5
def test(S,p,b,m,fit,C,lo=25000,hi=50000): return decode(S,p,b,m,fit,RSG,lo,hi,C)
if __name__=='__main__':
    CF=json.load(open('FROZEN_syc.json')); [os.makedirs(x,exist_ok=True) for x in ('sfit','stest','sval')]
    if sys.argv[1]=='val':
        for f in sys.argv[2:]:
            n=os.path.basename(f)[:-4]; w=n.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:5]); b,mode,kind=w[5:8]; C=CF[p[:2]]; t=time.time(); nv=5000; o=decode(S,p,b,mode,pickle.load(open(f,'rb')),RSG,20000,20000+nv,C); report(n,o,nv,t,S,p,b)
            e={k:syc.ler([(pred(S,p,b,r,d,20000,20000+nv)!=o[r][2]).mean() for r in RSG],nv) for k,d in DECS.items()}; print('   per round %',' '.join('%s %.3f'%(k,100*v) for k,v in e.items()),'| mine %.3f'%(100*syc.ler([((o[r][0]>0)!=o[r][2]).mean() for r in RSG],nv)),flush=True); np.savez_compressed(f'sval/{n}.npz',**{f'llr{r}':v[0].astype(np.float32) for r,v in o.items()})
        sys.exit()
    D_,what,part,parts=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); C=CF[D_]; kinds=sys.argv[5].split(',') if len(sys.argv)>5 else ['free','lab']
    jobs=[(S,p,b,m) for S in ('syc_even','syc_odd') for p in C['patches'] for b in 'XZ' for m in ('leak','blind')]
    for S,p,b,m in jobs[part::parts]:
        n=f'{S}_{p}_{b}_{m}'
        if what in('free','lab'):
            f=f'sfit/{n}_{what}.pkl'
            if os.path.exists(f): continue
            if what=='lab' and not os.path.exists(f'sfit/{n}_free.pkl'): print('missing',n,flush=True); continue
            x=dict(gpipe.fitfree(S,p,b,m,C),side=False) if what=='free' else fitlab(S,p,b,m,pickle.load(open(f'sfit/{n}_free.pkl','rb')),C); pickle.dump(x,open(f,'wb'))
        else:
            for kind in kinds:
                f=f'sfit/{n}_{kind}.pkl'; g=f'stest/{n}_{kind}.npz'
                if not os.path.exists(f) or os.path.exists(g): continue
                t=time.time(); o=test(S,p,b,m,pickle.load(open(f,'rb')),C); np.savez_compressed(g,**{f'llr{r}':v[0].astype(np.float32) for r,v in o.items()},**{f'ev{r}':v[1].astype(np.float32) for r,v in o.items()}); print('scored',g,round(time.time()-t),'s',flush=True)
