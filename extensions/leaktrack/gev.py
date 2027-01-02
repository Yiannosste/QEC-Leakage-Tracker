"""Google 72Q, detection events only (no raw measured bits), so the decoder sees exactly what Google's decoders see.
Why: the 50 000 shots of a run come from only 10 initial bit strings, 5 000 shots in a row each. Raw bits can tell the strings apart, so they are left out to rule out any label leak.
ev  = the label-free fit of gpipe.py with the two rates per raw bit merged, then a few more EM passes without the raw bits
lab = ev trained further on the labels of the fit shots
gev.py d3|d5 ev|lab|test part parts [kinds]      gev.py val file.pkl ... (validation of finished fits)"""
import gpipe; from gpipe import *
def restore(S,patch,b,fit,rs=RSG,side=None):
    side=fit.get('side',True) if side is None else side; pr,M=gpipe.restore(S,patch,b,fit,rs)
    if not side:
        q=P5(M,False); q.p=np.repeat(pr.p.mean(1,keepdims=True),2,1); q.b0,q.b,q.d=pr.b0,pr.b,pr.d; q.t=np.repeat(pr.t.mean(1,keepdims=True),2,1); pr=q
    return pr,M
def fitev(S,patch,b,mode,fit,C,log=print):
    t=time.time(); pr,M=restore(S,patch,b,fit,side=False); pr,h=em(S,patch,b,mode,pr,M,C,C['ev_iters'],C[mode]['em2_shots'],seed=2); log('done ev',S,patch,b,mode,h,round(time.time()-t),'s',flush=True); return dict(pick(pr,fit['cl']),side=False)
def fitlab(S,patch,b,mode,fit,C,log=print):
    t=time.time(); pr,M=restore(S,patch,b,fit); tr={r:data(S,patch,b,r,0,20000) for r in RSG}
    for seed,(steps,n,lr) in enumerate(C['labels'][mode],1): adam(mode,pr,M,tr,steps,n,lr=lr,dcut=C['labels']['dcut'],delta=C['labels']['dcut']/10,K=C['K'],seed=seed,every=steps,log=lambda *a,**k:log(S,patch,b,mode,*a,**k))
    log('done labels',S,patch,b,mode,round(time.time()-t),'s',flush=True); return dict(pick(pr,fit['cl']),side=pr.side)
def decode(S,patch,b,mode,fit,rs,lo,hi,C,levels=None,flo=None):
    pr,M=restore(S,patch,b,fit,rs); out={}
    for r in rs:
        X,O,Q=data(S,patch,b,r,lo,hi); l,e,u=cascade(as6(M[r]),X,Q if pr.side else None,pr.args(M[r],r),mode!='leak',levels=[tuple(x) for x in (levels or C['levels'])],flo=C['floor'] if flo is None else flo); out[r]=(l,e+pr.evfix(M[r],r,Q),O,u)
    return out
def report(n,o,nv,t,S,p,b):
    print(n,'fails',sum(int(((l>0)!=O).sum()) for l,e,O,u in o.values()),'exp %.0f'%sum((1/(1+np.exp(np.abs(v[0])))).sum() for v in o.values()),'ev %.3f'%np.mean([v[1].mean() for v in o.values()]),'%.0f us/round'%((time.time()-t)/nv/sum(o)*1e6),{k:sum(int((pred(S,p,b,r,d,20000,20000+nv)!=o[r][2]).sum()) for r in o) for k,d in DECS.items()},flush=True)
if __name__=='__main__':
    CF=json.load(open('FROZEN_google.json')); [os.makedirs(x,exist_ok=True) for x in ('gfit','gtest','gval')]
    if sys.argv[1]=='val':
        for f in sys.argv[2:]:
            n=os.path.basename(f)[:-4]; w=n.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode,kind=w[6:9]; C=CF[p[:2]]; t=time.time(); nv=5000 if p[:2]=='d3' else 3000; o=decode(S,p,b,mode,pickle.load(open(f,'rb')),RSG,20000,20000+nv,C); report(n,o,nv,t,S,p,b); np.savez_compressed(f'gval/{n}.npz',**{f'llr{r}':v[0].astype(np.float32) for r,v in o.items()})
        sys.exit()
    D_,what,part,parts=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); C=CF[D_]; kinds=sys.argv[5].split(',') if len(sys.argv)>5 else ['ev','lab']
    jobs=[(S,p,b,m) for S in ('sample_11','sample_07') for p in C['patches'] for b in 'XZ' for m in ('leak','blind')]
    if what=='lab': jobs=[j for j in jobs if j[0] in C['labels']['samples']]
    for S,p,b,m in jobs[part::parts]:
        n=f'{S}_{p}_{b}_{m}'
        if what in('ev','lab'):
            f=f'gfit/{n}_{what}.pkl'; src=f"gfit/{n}_{'free' if what=='ev' else 'ev'}.pkl"
            if os.path.exists(f): continue
            if not os.path.exists(src): print('missing',src,flush=True); continue
            x=(fitev if what=='ev' else fitlab)(S,p,b,m,pickle.load(open(src,'rb')),C); pickle.dump(x,open(f,'wb'))
        else:
            for kind in kinds:
                f=f'gfit/{n}_{kind}.pkl'; g=f'gtest/{n}_{kind}.npz'
                if not os.path.exists(f) or os.path.exists(g): continue
                t=time.time(); lo=CF['test_from']; o=decode(S,p,b,m,pickle.load(open(f,'rb')),RSG,lo,lo+CF['test_shots'],C); np.savez_compressed(g,**{f'llr{r}':v[0].astype(np.float32) for r,v in o.items()},**{f'ev{r}':v[1].astype(np.float32) for r,v in o.items()}); print('scored',g,round(time.time()-t),'s',flush=True)
