"""Google 72Q (set2): label-free fit, search for pair mechanisms, label training, and the one-time test. All settings in FROZEN_google.json.
fit on shots 0..19999, choices on 20000..24999 of two development settings, score 25000..49999 once.
usage: gpipe.py d3|d5 fit|test part parts   |   gpipe.py dev S patch basis mode tag"""
import os; os.environ['SIDE']='1'
import sys,time,json,pickle; from pairs import *; from cascade import *
def find_pairs(S,patch,b,mode,old,C,log=print):
    """two EM passes over every pair of faults on two qubits in the same round, then EM on the classes the data asks for"""
    rs,leak=C['rs'],mode=='leak'; M0={r:model5(S,patch,b,r) for r in rs}; rng=np.random.default_rng(0); tr={r:data(S,patch,b,r,0,20000) for r in rs}; kw=dict(K=1000,dcut=1e-3,delta=1e-5); p0=2e-5; keep=None; t=time.time(); cand={}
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
def models(S,patch,b,cl): return {r:pack(S,patch,b,r,cl) if cl else model5(S,patch,b,r) for r in RSG}
def em(S,patch,b,mode,pr,M,C,nit,nb,seed=1):
    rng=np.random.default_rng(seed); tr={r:data(S,patch,b,r,0,20000) for r in RSG}; h=[]
    for it in range(nit): A,ev,dead,nll,_=estep5(pr,M,tr,rng,nb,mode=='leak',dict(K=C['K'],dcut=C['em_dcut'],delta=C['em_dcut']/10)); mstep5(pr,A,(it+1)**-.6 if it else 1.,mode=='leak'); h.append(round(float(ev),3))
    return pr,h
def fitall(S,patch,b,mode,C,log=print):
    c=C[mode]; t=time.time(); pr,M=fit5(S,patch,b,mode,c['em_iters'],c['em_shots'],dcut=C['em_dcut'],delta=C['em_dcut']/10,K=C['K'],tag='final',log=log); cl={}
    if 'pairs' in C:
        cl=find_pairs(S,patch,b,mode,pr,C['pairs'],log); M=models(S,patch,b,cl); p2=merge(P5(M,True),pr)
        for k,p in cl.items():
            if k in p2.ci: p2.p[p2.ci[k]]=p
        pr,h=em(S,patch,b,mode,p2,M,C,C['pairs']['em_iters'],c['em_shots']); log(S,patch,b,mode,'refit ev',h[-3:],flush=True)
    free=dict(cl=cl,par={k:getattr(pr,k).copy() for k in ('p','b0','b','d','t')},ci=list(pr.ci)); lab=None
    if c.get('lab_steps'): 
        adam(mode,pr,M,{r:data(S,patch,b,r,0,20000) for r in RSG},c['lab_steps'],c['lab_shots'],dcut=C['lab_dcut'],delta=C['lab_dcut']/10,K=C['K'],every=c['lab_steps'],log=lambda *a,**k:log(S,patch,b,mode,*a,**k)); lab=dict(cl=cl,par={k:getattr(pr,k).copy() for k in ('p','b0','b','d','t')},ci=list(pr.ci))
    log('done',S,patch,b,mode,round(time.time()-t),'s',flush=True); return free,lab
def decode(S,patch,b,mode,fit,rs,lo,hi,C):
    M=models(S,patch,b,fit['cl']); pr=P5(M,True); assert list(pr.ci)==fit['ci']; [setattr(pr,k,v) for k,v in fit['par'].items()]; out={}
    for r in rs:
        X,O,Q=data(S,patch,b,r,lo,hi); l,e,u=cascade(as6(M[r]),X,Q,pr.args(M[r],r),mode!='leak',levels=[tuple(x) for x in C['levels']],flo=C['floor']); out[r]=(l,e+pr.evfix(M[r],r,Q),O,u)
    return out
if __name__=='__main__':
    CF=json.load(open('FROZEN_google.json')) if os.path.exists('FROZEN_google.json') else {}
    if sys.argv[1]=='dev':
        S,patch,b,mode,tag=sys.argv[2:7]; C=json.load(open(sys.argv[7]))[patch[:2]]; free,lab=fitall(S,patch,b,mode,C); os.makedirs('gdev',exist_ok=True); pickle.dump((free,lab),open(f'gdev/{S}_{patch}_{b}_{mode}_{tag}.pkl','wb'))
        for nm,f in (('label-free',free),('labels',lab)):
            if f is None: continue
            t=time.time(); o=decode(S,patch,b,mode,f,RSG,20000,25000 if patch[:2]=='d3' else 23000,C); n=len(o[5][0]); print(S,patch,b,mode,tag,nm,'fails',sum(int(((l>0)!=O).sum()) for l,e,O,u in o.values()),'ev %.3f'%np.mean([e.mean() for l,e,O,u in o.values()]),'us/round %.0f'%((time.time()-t)/n/sum(o)*1e6),{k:sum(int((pred(S,patch,b,r,d,20000,20000+n)!=o[r][2]).sum()) for r in o) for k,d in DECS.items()},flush=True)
    else:
        D_,what,part,parts=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); C=CF[D_]; os.makedirs('gfit',exist_ok=True); os.makedirs('gtest',exist_ok=True)
        jobs=[(S,p,b,m) for S in ('sample_11','sample_07') for p in C['patches'] for b in 'XZ' for m in ('leak','blind')]
        for S,p,b,m in jobs[part::parts]:
            f=f'gfit/{S}_{p}_{b}_{m}.pkl'
            if what=='fit':
                if not os.path.exists(f): x=fitall(S,p,b,m,C); pickle.dump(x,open(f,'wb'))
            elif os.path.exists(f):
                for nm,x in zip(('free','lab'),pickle.load(open(f,'rb'))):
                    g=f'gtest/{S}_{p}_{b}_{m}_{nm}.npz'
                    if x is None or os.path.exists(g): continue
                    t=time.time(); o=decode(S,p,b,m,x,RSG,25000,25000+C['test_shots'],C); np.savez_compressed(g,**{f'llr{r}':v[0].astype(np.float32) for r,v in o.items()},**{f'ev{r}':v[1].astype(np.float32) for r,v in o.items()}); print('scored',g,round(time.time()-t),'s',flush=True)
