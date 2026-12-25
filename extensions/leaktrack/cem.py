"""Learning with a correction for the pruned beam. The beam drops leaks that leave a weak trace, so plain EM ends with leak rates that are too low.
Fix: draw as many shots from the current model, run the same pruned E step on them, and move every rate until real shots and model shots give the same counts. The pruning error then cancels.
cem.py fit.pkl out.pkl iterations shots dcut [what: leak | all]"""
import sys; from gev import *; from fsamp import fsample
lgt=lambda p:np.log(p/(1-p)); sig=lambda x:1/(1+np.exp(-x))
def synth(pr,M,n,rng,leak):
    out={}
    for r,m in M.items(): D,O=fsample(m,pr.args(m,r),n,rng,leak); out[r]=(D,O,np.zeros((n,1),np.uint8))
    return out
def step(pr,M,tr,nb,rng,leak,kw,eta,what='all',k0=12.):
    """one update: log rate += eta * log(counts on real shots / counts on model shots)"""
    A,ev,dead,nll,n=estep5(pr,M,tr,rng,nb,leak,kw); B,ev2,dead2,nll2,n2=estep5(pr,M,synth(pr,M,nb,rng,leak),rng,nb,leak,kw); f=n/n2; lr=lambda x,y,k:np.log((x+k)/(y*f+k)); I={}
    if leak:
        for k in ('b0','b'): x=lr(A[k][:,0],B[k][:,0],3.); I[k]=x; setattr(pr,k,np.clip(getattr(pr,k)*np.exp(eta*x),1e-7,.2))
        q=lambda Z:(Z['d'][:,0]+2*pr.d*10)/(Z['d'][:,1]+20.); x=lgt(q(A))-lgt(q(B)); I['d']=x; pr.d=sig(lgt(pr.d)+eta*x)
        if what=='all':
            KA,NA=kicks(A['t'],pr.sk); KB,NB=kicks(B['t'],pr.sk); q=lambda K,N:(K+30*pr.t)/(K+N+30); x=lgt(q(KA,NA))-lgt(q(KB,NB)); pr.t=np.clip(sig(lgt(np.clip(pr.t,.005,.995))+eta*x),.005,.995)
    if what=='all': x=lr(A['p'].sum(1),B['p'].sum(1),k0); pr.p=np.clip(pr.p*np.exp(eta*x)[:,None],1e-7,.45); I['p']=x
    tot=lambda Z:Z['b'][:,0].sum()+Z['b0'][:,0].sum()
    return dict(ev=round(ev,3),ev_model=round(ev2,3),births=(round(tot(A)/n,3),round(tot(B)/n2,3)),errors=(round(A['p'].sum()/n,3),round(B['p'].sum()/n2,3)),sum_b=round(float(pr.b.sum()),5),rms_p=round(float(np.sqrt(np.mean(I['p']**2))),3) if 'p' in I else None,dead=(dead,dead2))
def cem(S,p,b,mode,fit,nit,nb,dcut,what='all',seed=5,log=print,rs=RSG,K=1000,threads=1,lo=0,hi=20000):
    pr,M=restore(S,p,b,fit,rs); leak=mode=='leak'; tr={r:data(S,p,b,r,lo,hi) for r in rs}; rng=np.random.default_rng(seed); kw=dict(K=K,dcut=dcut,delta=dcut/10,flo=1e-3,threads=threads); M={r:as6(m) for r,m in M.items()}; avg=None; na=0
    for it in range(nit):
        t=time.time(); eta=1. if it<nit//2 else .5; I=step(pr,M,tr,nb,rng,leak,kw,eta,what); log(it,'%.0f s'%(time.time()-t),I,flush=True)
        if it>=nit//2: x={k:np.log(np.maximum(getattr(pr,k),1e-9)) for k in ('p','b0','b','d','t')}; avg=x if avg is None else {k:avg[k]+x[k] for k in x}; na+=1
    for k in avg: setattr(pr,k,np.exp(avg[k]/na))
    return dict(pick(pr,fit['cl']),side=pr.side),pr,M
if __name__=='__main__':
    f,out,nit,nb,dc=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); what=sys.argv[6] if len(sys.argv)>6 else 'all'; nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); th=int(os.environ.get('TH','1'))
    x,pr,M=cem(S,p,b,mode,fit,nit,nb,dc,what,threads=th); pickle.dump(x,open(out,'wb')); print('saved',out,flush=True)
