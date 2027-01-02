"""Second training stage, with labels. Speech recognition does the same after Baum-Welch and calls it maximum mutual information (MMI) training: move the rates so that the right answer becomes likelier.
1. Decode the fit shots once with the label-free model.
2. For every shot that is not already certain, the backward pass gives the derivative of the log-odds with respect to every rate.
3. With these, moving the rates is one penalized logistic regression. The penalty keeps each rate close to its label-free value, in units of how many events the syndrome showed for it.
4. The strength of the penalty comes from cross-validation inside the fit shots.
mmi.py SET PATCH BASIS MODE KIND NEWKIND [key=value ...]      e.g. mmi.py sample_11 d5_at_q5_5 X leak ev lab"""
import os,sys,json,time,pickle; os.environ['SIDE']='0'
SYC=len(sys.argv)>1 and sys.argv[1].startswith('syc')
import numpy as np
if SYC: import sycpipe as gp; FD='sfit'
else: import gev as gp; FD='gfit'
from gev import restore,cascade,as6,data,estep5,kicks,lgt,sig,pick
import gev; RSG=list(gp.RSG)
from multiprocessing import Pool
from scipy.optimize import minimize
def layout(pr,leak):
    nc,nq,nk=len(pr.p),len(pr.b),len(pr.t); s=[('p',nc)]+([('b0',nq),('b',nq),('d',nq),('t',2*nk)] if leak else []); o=np.cumsum([0]+[n for _,n in s]); return {k:slice(o[i],o[i+1]) for i,(k,_) in enumerate(s)},int(o[-1])
def theta(pr,L): f=lambda k:pr.p[:,0] if k=='p' else pr.t[:,0].ravel() if k=='t' else getattr(pr,k); return np.concatenate([lgt(np.clip(f(k),1e-9,1-1e-9)) for k in L])
def put(pr,L,th):
    for k,s in L.items():
        v=sig(th[s]);
        if k=='p': pr.p=np.repeat(v[:,None],2,1)
        elif k=='t': pr.t=np.repeat(v.reshape(-1,1,2),2,1)
        else: setattr(pr,k,v)
def gradient(pr,m,r,L,npar,d,kw,ar,leak,l0):
    """derivative of the log-odds of one shot. The backward pass runs with the less likely label, so the division is safe"""
    lb=np.array([l0<0]); o=m.run(d[None],learn=True,blind=not leak,occ=leak,labels=lb,evw=0.,labw=1.,**kw,**ar); l=float(o[0][0]); c=o[2]; g=np.zeros(npar); g[L['p']]=np.bincount(pr.ix[r],c['err'].sum(1),minlength=len(pr.p))
    if leak:
        oc=o[3][0].astype(float); act=m.pB>0; g[L['b0']]=c['birth'][:,0]*act[:,0]; g[L['b']]=(c['birth']*act)[:,1:].sum(1)+pr.b*(oc[:,:-1]*act[:,1:]).sum(1); bk=c['back'][:,1:].sum(1); g[L['d']]=bk-pr.d*(bk+c['stay'][:,1:].sum(1))
        T=np.zeros((len(pr.t),2,2,2)); np.add.at(T,pr.kx[r],c['kick'][:m.np]); kk,kn=kicks(T,pr.sk); g[L['t']]=(kk-pr.t*(kk+kn))[:,0].ravel()
    P1=1/(1+np.exp(-np.clip(l,-30,30))); return l,(g/(1-P1) if lb[0] else -g/P1).astype(np.float32)
G={}
def job(a):
    r,lo,hi,C=a; pr,M,L,npar,leak,S,p,b=G['x']; m=as6(M[r]); X,O,_=data(S,p,b,r,lo,hi); ar=pr.args(M[r],r); t=time.time()
    l,e,u=cascade(m,X,None,ar,not leak,levels=[(C['dc0'],1000,C['lfine']),(C['dc1'],1000,0.)],flo=1e-3); rng=np.random.default_rng(1000*r+lo); y=np.where(O,1,-1); al=np.abs(l)
    w=np.where((al<C['lcut'])|((y*l<0)&(al<13)),1.,0.); q=(w==0)&(y*l>0); k=q&(rng.random(len(l))<C['keep']); w[k]=1/C['keep']; ix=np.nonzero(w)[0]; J=np.zeros((len(ix),npar),np.float32); l1=np.zeros(len(ix))
    for i,j in enumerate(ix): l1[i],J[i]=gradient(pr,m,r,L,npar,X[j],dict(K=1000,dcut=C['dc1'],delta=C['dc1']/10,flo=1e-3),ar,leak,l[j])
    return r,lo,l,O,ix,w[ix],J,l1,time.time()-t
def collect(S,p,b,mode,fit,C,procs=4,log=print):
    pr,M=restore(S,p,b,fit); leak=mode=='leak'; L,npar=layout(pr,leak); G['x']=(pr,M,L,npar,leak,S,p,b); n=C['nfit']; ch=C['chunk']; jobs=[(r,lo,min(lo+ch,n),C) for r in RSG[::-1] for lo in range(0,n,ch)]
    # events that the syndrome shows for every rate, on all fit shots together
    nb=C['nevents']; rng=np.random.default_rng(5); tr={r:data(S,p,b,r,0,n) for r in RSG}; t=time.time(); out=[]
    with Pool(procs) as P:
        for i,o in enumerate(P.imap_unordered(job,jobs)):
            out.append(o)
            if (i+1)%max(1,len(jobs)//5)==0: log(f'  {i+1}/{len(jobs)} parts, {time.time()-t:.0f} s',flush=True)
    A,ev,dead,nll,tot=estep5(pr,M,tr,rng,nb,leak,dict(K=1000,dcut=1e-3,delta=1e-4)); f=n/min(nb,n); N=np.zeros(npar); N[L['p']]=A['p'].sum(1)*f*(1-pr.p[:,0])
    if leak:
        N[L['b0']]=A['b0'][:,0]*f; N[L['b']]=A['b'][:,0]*f; N[L['d']]=A['d'][:,0]*f*(1-pr.d); kk,kn=kicks(A['t']*f,pr.sk); N[L['t']]=((kk+kn)*pr.t*(1-pr.t))[:,0].ravel()
    out.sort(key=lambda o:(o[0],o[1])); J=np.concatenate([o[6] for o in out]); w=np.concatenate([o[5] for o in out]); l1=np.concatenate([o[7] for o in out]); y=np.concatenate([np.where(o[3][o[4]],1,-1) for o in out]); g=np.concatenate([np.repeat(o[0],len(o[4])) for o in out])
    l=np.concatenate([o[2] for o in out]); O=np.concatenate([o[3] for o in out]); log('collected',len(l),'shots,',len(w),'with derivatives, failures',int(((l>0)!=O).sum()),'cpu %.0f s'%sum(o[8] for o in out),'wall %.0f s'%(time.time()-t),flush=True)
    return dict(J=J,w=w,l=l1,y=y,r=g,N=N,L=L,npar=npar,fails=int(((l>0)!=O).sum()),n=len(l))
def solve(J,l,y,w,N,lam,c0=5.,it=300,x0=None):
    """min sum w log(1+exp(-y(l+J x))) + lam/2 sum (N+c0) x^2, in scaled variables"""
    s=1/np.sqrt(lam*(N+c0)); Js=(J*s[None].astype(np.float32)); wf=w.astype(np.float64)
    def f(z):
        a=y*(l+Js@z.astype(np.float32)); v=np.logaddexp(0,-a); q=-wf*y*np.exp(-a-v); return float(wf@v+.5*z@z),(q.astype(np.float32)@Js).astype(float)+z
    o=minimize(f,np.zeros(len(s)) if x0 is None else x0/s,jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxcor=20)); return o.x*s,o
def cv(Q,lams,k=4,log=print):
    rng=np.random.default_rng(3); h=rng.integers(0,k,len(Q['w'])); best=None; res={}
    for lam in lams:
        nl=fl=0.;
        for i in range(k):
            a=h!=i; x,o=solve(Q['J'][a],Q['l'][a],Q['y'][a],Q['w'][a],Q['N']*(k-1)/k,lam); z=Q['y'][~a]*(Q['l'][~a]+Q['J'][~a]@x.astype(np.float32)); nl+=float(Q['w'][~a]@np.logaddexp(0,-z)); fl+=float(Q['w'][~a]@(z<0))
        res[lam]=(nl,fl); log('  lam %g  held-out nll %.1f  failures %.0f'%(lam,nl,fl),flush=True)
    z=Q['y']*Q['l']; log('  no change  nll %.1f  failures %.0f'%(float(Q['w']@np.logaddexp(0,-z)),float(Q['w']@(z<0))),flush=True); return min(res,key=lambda k:res[k][0]),res
DEF=dict(nfit=20000,chunk=2500,dc0=1e-3,dc1=3e-4,lfine=3.,lcut=6.,keep=.03,nevents=150,procs=4,outer=1,lams=[.003,.01,.03,.1,.3,1.])
if __name__=='__main__':
    S,p,b,mode,kind,new=sys.argv[1:7]; C=dict(DEF); [C.__setitem__(k,json.loads(v)) for k,v in (x.split('=') for x in sys.argv[7:])]; fit=pickle.load(open(f'{FD}/{S}_{p}_{b}_{mode}_{kind}.pkl','rb')); t=time.time(); info=[]
    for u in range(C['outer']):
        Q=collect(S,p,b,mode,fit,C,C['procs']); lam,res=cv(Q,C['lams']); x,o=solve(Q['J'],Q['l'],Q['y'],Q['w'],Q['N'],lam); pr,M=restore(S,p,b,fit); L,npar=layout(pr,mode=='leak'); put(pr,L,theta(pr,L)+x); info.append(dict(lam=lam,cv={str(k):v for k,v in res.items()},fails=Q['fails'],n=Q['n'],rms=float(np.sqrt((x**2).mean())),big=float(np.abs(x).max()))); print(S,p,b,mode,'round',u+1,json.dumps(info[-1]),'%.0f s'%(time.time()-t),flush=True); fit=dict(pick(pr,fit['cl']),side=False,mmi=info)
    pickle.dump(fit,open(f'{FD}/{S}_{p}_{b}_{mode}_{new}.pkl','wb'))
    if C.get('dump'): np.savez(f"gcache/mmi_{S}_{p}_{b}_{mode}.npz",**{k:Q[k] for k in ('J','w','l','y','r','N')})
