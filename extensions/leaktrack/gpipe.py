"""Google 72Q (set2), whole pipeline with the settings of FROZEN_google.json. Shots 0..19999 fit, 20000..24999 validation, 25000.. test (scored once).
free = label-free: EM on the syndrome, search for correlated errors, EM again.  lab = the same model trained further on the labels of the fit shots.
gpipe.py d3|d5 free|lab|test part parts      gpipe.py val file.pkl (validation of one fit)"""
import os; os.environ['SIDE']='1'
import sys,time,json,pickle; import pairs; from pairs5 import *; from pairfit5 import pack2; from cascade import *
def find_pairs(S,patch,b,mode,old,C,log=print):
    """d=3: two EM passes over every pair of faults on two qubits in the same round, then EM on the classes the data asks for"""
    from pairs import candidates
    rs,leak=C['rs'],mode=='leak'; M0={r:model5(S,patch,b,r) for r in rs}; rng=np.random.default_rng(0); tr={r:data(S,patch,b,r,0,20000) for r in rs}; kw=dict(K=1000,dcut=1e-3,delta=1e-5); p0=2e-5; t=time.time(); cand={}
    for r in rs: c=stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); cand[r]=[(D,o,key(M0[r],D,o)) for D,o,s in candidates(c,M0[r])]
    def build(cl): ME={r:extend5(M0[r],[(D,o) for D,o,k in cand[r] if cl is None or k in cl]) for r in rs}; pr=P5(ME,True); return ME,merge(pr,old)
    def step(pr,ME,isx,g,nb):
        A,ev,dead,nll,_=estep5(pr,ME,tr,rng,nb,leak,kw); mstep5(pr,A,g,leak); pr.p[isx]=np.clip((pr.S['p'].sum(1)*pr.W+p0)/(pr.S['n'].sum(1)*pr.W+1),1e-8,.4)[isx][:,None]; return A
    ME,pr=build(None); isx=np.array([k[0]=='x' for k in pr.ci]); names=list(pr.ci); A=step(pr,ME,isx,1.,C['nb']); s=A['p'].sum(1)/np.maximum(A['n'].sum(1),1)/p0
    cl={names[i]:float(pr.p[i,0]) for i in np.nonzero(isx&(s>C['screen']))[0]}; n0=int(isx.sum()); t1=time.time()-t
    ME,pr=build(cl); isx=np.array([k[0]=='x' for k in pr.ci]); names=list(pr.ci)
    for i in np.nonzero(isx)[0]: pr.p[i]=cl[names[i]]
    for it in range(C['nit']): step(pr,ME,isx,(it+1)**-.6 if it else 1.,C['nb'])
    out={names[i]:float(pr.p[i,0]) for i in np.nonzero(isx)[0] if pr.p[i,0]>C['thr']}; log(S,patch,b,mode,'pairs: classes',n0,'after screening',len(cl),'kept',len(out),'time %.0f+%.0f s'%(t1,time.time()-t-t1),flush=True); return out
def pack(S,patch,b,r,cl): return model5(S,patch,b,r) if not cl else pairs.pack(S,patch,b,r,cl) if patch[:2]=='d3' else pack2(S,patch,b,r,cl)
def models(S,patch,b,cl,rs=RSG): return {r:pack(S,patch,b,r,cl) for r in rs}
def em(S,patch,b,mode,pr,M,C,nit,nb,seed=1):
    rng=np.random.default_rng(seed); tr={r:data(S,patch,b,r,0,20000) for r in RSG}; h=[]
    for it in range(nit): A,ev,dead,nll,_=estep5(pr,M,tr,rng,nb,mode=='leak',dict(K=C['K'],dcut=C['em_dcut'],delta=C['em_dcut']/10)); mstep5(pr,A,(it+1)**-.6 if it else 1.,mode=='leak'); h.append(round(float(ev),3))
    return pr,h
def pick(pr,cl): return dict(cl=cl,par={k:getattr(pr,k).copy() for k in ('p','b0','b','d','t')},ci=list(pr.ci))
def fitfree(S,patch,b,mode,C,log=print):
    c=C[mode]; t=time.time(); q=C['pairs']; f1=f'gcache/stage1_{S}_{patch}_{b}_{mode}.npz'
    if os.path.exists(f1): M=models(S,patch,b,{}); pr=P5(M).load(f1)
    else: pr,M=fit5(S,patch,b,mode,c['em_iters'],c['em_shots'],dcut=C['em_dcut'],delta=C['em_dcut']/10,K=C['K'],tag='final',log=log); pr.save(f1)
    if patch[:2]=='d3': cl=find_pairs(S,patch,b,mode,pr,q,log)
    else: cl={k:p for p,k,d in search(S,patch,b,mode,pr,q['rs0'],q['nb0'],q['rs1'],q['nb1'],q['nit'],q['thr'],maxd=q['maxd'],log=lambda *a,**k:None) if p>q['thr']}; log(S,patch,b,mode,'pairs kept',len(cl),'%.0f s'%(time.time()-t),flush=True)
    M=models(S,patch,b,cl); p2=merge(P5(M,True),pr)
    for k,p in cl.items():
        if k in p2.ci: p2.p[p2.ci[k]]=p
    pr,h=em(S,patch,b,mode,p2,M,C,q['em_iters'],c['em2_shots']); log('done',S,patch,b,mode,'refit ev',h[-3:],round(time.time()-t),'s',flush=True); return pick(pr,cl)
def restore(S,patch,b,fit,rs=RSG):
    M=models(S,patch,b,fit['cl'],rs); pr=P5(M,True)
    if list(rs)==RSG: assert list(pr.ci)==fit['ci']
    ix=[fit['ci'].index(k) for k in pr.ci]; pr.p=fit['par']['p'][ix].copy(); pr.b0,pr.b,pr.d=(fit['par'][k].copy() for k in ('b0','b','d')); k0=P5({r:model5(S,patch,b,r) for r in RSG},True).ki; pr.t=fit['par']['t'][[k0[k] for k in pr.ki]].copy(); return pr,M
def fitlab(S,patch,b,mode,fit,C,log=print):
    t=time.time(); pr,M=restore(S,patch,b,fit); tr={r:data(S,patch,b,r,0,20000) for r in RSG}
    for seed,(steps,n,lr) in enumerate(C['labels'][mode],1): adam(mode,pr,M,tr,steps,n,lr=lr,dcut=C['labels']['dcut'],delta=C['labels']['dcut']/10,K=C['K'],seed=seed,every=steps,log=lambda *a,**k:log(S,patch,b,mode,*a,**k))
    log('done labels',S,patch,b,mode,round(time.time()-t),'s',flush=True); return pick(pr,fit['cl'])
def decode(S,patch,b,mode,fit,rs,lo,hi,C):
    pr,M=restore(S,patch,b,fit,rs); out={}
    for r in rs:
        X,O,Q=data(S,patch,b,r,lo,hi); l,e,u=cascade(as6(M[r]),X,Q,pr.args(M[r],r),mode!='leak',levels=[tuple(x) for x in C['levels']],flo=C['floor']); out[r]=(l,e+pr.evfix(M[r],r,Q),O,u)
    return out
if __name__=='__main__':
    CF=json.load(open('FROZEN_google.json')); os.makedirs('gfit',exist_ok=True); os.makedirs('gtest',exist_ok=True); os.makedirs('gval',exist_ok=True)
    if sys.argv[1]=='val':
        for f in sys.argv[2:]:
            n=os.path.basename(f)[:-4]; w=n.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:5]); b,mode,kind=w[5:8]; C=CF[p[:2]]; t=time.time(); nv=5000 if p[:2]=='d3' else 3000; o=decode(S,p,b,mode,pickle.load(open(f,'rb')),RSG,20000,20000+nv,C)
            print(n,'fails',sum(int(((l>0)!=O).sum()) for l,e,O,u in o.values()),'exp %.0f'%sum((1/(1+np.exp(np.abs(v[0])))).sum() for v in o.values()),'ev %.3f'%np.mean([v[1].mean() for v in o.values()]),'%.0f us/round'%((time.time()-t)/nv/sum(o)*1e6),{k:sum(int((pred(S,p,b,r,d,20000,20000+nv)!=o[r][2]).sum()) for r in o) for k,d in DECS.items()},flush=True); np.savez_compressed(f'gval/{n}.npz',**{f'llr{r}':v[0].astype(np.float32) for r,v in o.items()})
        sys.exit()
    D_,what,part,parts=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); C=CF[D_]
    jobs=[(S,p,b,m) for S in ('sample_11','sample_07') for p in C['patches'] for b in 'XZ' for m in ('leak','blind')]
    if what=='lab': jobs=[j for j in jobs if j[0] in C['labels']['samples']]
    for S,p,b,m in jobs[part::parts]:
        n=f'{S}_{p}_{b}_{m}'
        if what in('free','lab'):
            f=f'gfit/{n}_{what}.pkl'
            if os.path.exists(f): continue
            if what=='lab' and not os.path.exists(f'gfit/{n}_free.pkl'): print('missing',n); continue
            x=fitfree(S,p,b,m,C) if what=='free' else fitlab(S,p,b,m,pickle.load(open(f'gfit/{n}_free.pkl','rb')),C); pickle.dump(x,open(f,'wb'))
        else:
            for kind in ('free','lab'):
                f=f'gfit/{n}_{kind}.pkl'; g=f'gtest/{n}_{kind}.npz'
                if not os.path.exists(f) or os.path.exists(g): continue
                t=time.time(); lo=CF['test_from']; o=decode(S,p,b,m,pickle.load(open(f,'rb')),RSG,lo,lo+CF['test_shots'],C); np.savez_compressed(g,**{f'llr{r}':v[0].astype(np.float32) for r,v in o.items()},**{f'ev{r}':v[1].astype(np.float32) for r,v in o.items()}); print('scored',g,round(time.time()-t),'s',flush=True)
