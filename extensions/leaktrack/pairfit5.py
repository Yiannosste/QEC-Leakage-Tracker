"""d=5: refit with the pair mechanisms, validation with the cascade. pairfit5.py S patch basis mode init pairs.pkl thr nit nb save [nv]"""
import sys; from pairs5 import *; from cascade import *
def pack2(S,patch,b,r,classes,maxd=3.7):
    m=model5(S,patch,b,r); c=stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); return extend5(m,[(D,o) for D,o,d in candidates2(c,m,maxd) if key(m,D,o) in classes])
def refit(S,patch,b,mode,old,cl,nit,nb,dcut,maxd=3.7,log=print,seed=1,rs=RSG,lo=0,hi=20000):
    t=time.time(); ME={r:pack2(S,patch,b,r,cl,maxd) for r in rs}; pr=merge(P5(ME,True),old); names=list(pr.ci); isx=np.array([k[0]=='x' for k in names]); 
    for k,p in cl.items():
        if k in pr.ci: pr.p[pr.ci[k]]=p
    log('classes',len(cl),int(isx.sum()),'width',max(m.width for m in ME.values()),'%.0f s'%(time.time()-t),flush=True); rng=np.random.default_rng(seed); tr={r:data(S,patch,b,r,lo,hi) for r in rs}; h=[]
    for it in range(nit): A,ev,dead,nll,_=estep5(pr,ME,tr,rng,nb,mode=='leak',dict(K=1000,dcut=dcut,delta=dcut/10)); mstep5(pr,A,(it+1)**-.6 if it else 1.,mode=='leak'); h.append(round(float(ev),3))
    log('refit',h[-3:],'extra sum per round %.4f'%(sum(pr.p[pr.ix[rs[-1]][j],0] for j,k in enumerate(ME[rs[-1]].ck) if k[0]=='x')/ME[rs[-1]].R),'%.0f s'%(time.time()-t),flush=True); return pr,ME
def valid(S,patch,b,mode,pr,ME,rs,nv,tag='',log=print,**kw):
    tot=0; ex=0; ev=[]; out={}
    for r in rs:
        D,O,Q=data(S,patch,b,r,20000,20000+nv); t=time.time(); l,e,u=cascade(as6(ME[r]),D,Q if pr.side else None,pr.args(ME[r],r),mode!='leak',**kw); w=(l>0)!=O; tot+=int(w.sum()); ex+=float((1/(1+np.exp(np.abs(l)))).sum()); ev.append(float((e+pr.evfix(ME[r],r,Q)).mean())); out[r]=(l,e,w); log(tag,'r',r,'fails',int(w.sum()),'exp %.0f'%(1/(1+np.exp(np.abs(l)))).sum(),'ev %.2f'%ev[-1],u,'%.2f ms/round'%((time.time()-t)/nv/r*1e3),{k:int((pred(S,patch,b,r,d,20000,20000+nv)!=O).sum()) for k,d in DECS.items()},flush=True)
    log(tag,'TOTAL fails',tot,'exp %.0f'%ex,'ev %.3f'%np.mean(ev),flush=True); return out
if __name__=='__main__':
    S,patch,b,mode,init,pk,thr,nit,nb,save=sys.argv[1:11]; nv=int(sys.argv[11]) if len(sys.argv)>11 else 3000; old=P5({r:model5(S,patch,b,r) for r in RSG},True).load(init); cl={x[1]:x[0] for x in pickle.load(open(pk,'rb')) if x[0]>float(thr)}
    pr,ME=refit(S,patch,b,mode,old,cl,int(nit),int(nb),3e-4 if patch[:2]=='d5' else 1e-3); pickle.dump(dict(cl=cl,par={k:getattr(pr,k) for k in ('p','b0','b','d','t')},ci=list(pr.ci)),open(save,'wb'))
    valid(S,patch,b,mode,pr,ME,RSG[::-1],nv,tag=f'{mode} pairs {thr}',levels=[(1e-3,1000,3.),(1e-4,1000,0.)])
