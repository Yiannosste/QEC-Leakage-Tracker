"""Google 72Q with raw measured bits as side information: model, tied parameters, label-free EM, label training"""
import sys,copy; from g72 import *; from lt5 import LT5
from ev72 import DECS
SIDE=os.environ.get('SIDE','1')=='1'
def recs(c):
    """detector -> list of measurement indices, observable -> indices, measurement -> qubit"""
    n=0; dets=[]; ob=set(); mq=[]
    for i in c.flattened():
        if i.name in ('M','MZ','MX','MR'): 
            for t in i.targets_copy(): mq.append(t.value); n+=1
        elif i.name=='DETECTOR': dets.append([n+t.value for t in i.targets_copy()])
        elif i.name=='OBSERVABLE_INCLUDE': ob^={n+t.value for t in i.targets_copy()}
    return dets,ob,mq
def model5(S,patch,b,r):
    f=f'gcache/s5_{S}_{patch}_{b}_r{r:02d}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    c=stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); m=copy.copy(model(S,patch,b,r)); m.__class__=LT5; dets,ob,mq=recs(c); pos=np.empty(m.nd,int); pos[m.key]=np.arange(m.nd)
    fl={}
    for i,d in enumerate(dets):
        for k in d: fl.setdefault(k,set()).add(int(pos[i]))
    sig={(tuple(sorted(v)),int(k in ob)):k for k,v in fl.items()}; ms=[sig.get((tuple(D),o),-1) for D,o,p in m.mech]
    # layer of each measurement, own measurement of a leaked qubit, otherwise the latest single-qubit record of the detector
    lay=[]; l=-1; prev=False
    for i in c.flattened():
        if i.name in ('M','MZ','MX','MR'):
            if not prev: l+=1; prev=True
            lay+=[l]*len(i.targets_copy())
        elif i.name in ('TICK','CX','H','CZ','R'): prev=False
    pq,pr,pp=m.ip[9],m.ip[10],m.ip[8]; ps=np.full(max(m.np,1),-1); kind=np.zeros(max(m.np,1),int)
    for i in range(m.nd):
        d=dets[m.key[i]]; top=max(lay[k] for k in d); last=[k for k in d if lay[k]==top]; fin=len(last)>1 or len(d)>2
        for p in range(pp[i],pp[i+1]):
            q=m.ids[pq[p]]; own=[k for k in d if mq[k]==q and lay[k]==pr[p]]
            if own: ps[p]=own[0]; kind[p]=1
            elif not fin: ps[p]=last[0]; kind[p]=2
    m.prep5(ms,ps); m.kind=kind; m.nmeas=c.num_measurements; pickle.dump(m,open(f,'wb')); return m
def data(S,patch,b,r,lo=0,hi=HALF): 
    D,O=shots(S,patch,b,r,lo,hi); return D,O,rd(path(S,patch,b,r)+'/measurements.b8',50000,model5(S,patch,b,r).nmeas)[lo:hi]
class P5:
    """rates conditional on the true value s of the raw bit (before the error): p[class][s], kick chance t[class][s][parity before].
    A measured m comes from s = m (no flip) or s = 1-m (flip), so the odds of a flip given m are p[1-m] / (1 - p[m])."""
    def __init__(s,models,side=SIDE):
        s.ci={}; s.ki={}; p0=[]; sc=[]; sk=[]; s.side=side
        for m in models.values():
            for k,x,a in zip(m.ck,m.mech,m.ms):
                if k not in s.ci: s.ci[k]=len(p0); p0.append(x[2]); sc.append(a>=0)
                assert sc[s.ci[k]]==(a>=0)
            for k,a in zip(m.kk,m.ps): 
                if k not in s.ki: s.ki[k]=len(s.ki); sk.append(a>=0)
                assert sk[s.ki[k]]==(a>=0)
        s.ix={r:np.array([s.ci[k] for k in m.ck]) for r,m in models.items()}; s.kx={r:np.array([s.ki[k] for k in m.kk],int) for r,m in models.items()}
        s.sc=np.array(sc)&side; s.sk=np.array(sk)&side; nq=next(iter(models.values())).nq; s.p0=np.array(p0); s.p=np.repeat(s.p0[:,None],2,1); s.b0=np.full(nq,2e-3); s.b=np.full(nq,1e-3); s.d=np.full(nq,.05); s.t=np.full((len(s.ki),2,2),.5); s.S=None; s.W=4.
    def args(s,m,r):
        pB=np.repeat(s.b[:,None],m.R,1); pB[:,0]=s.b0; pB=np.where(m.pB>0,pB,0); e0,e1=s.p[s.ix[r],0],s.p[s.ix[r],1]; o0=e1/(1-e0); o1=e0/(1-e1); u=s.t[s.kx[r]]; T=np.empty((len(u),2,2,2))
        for mm in (0,1):
            for c in (0,1): T[:,mm,c,c]=1-u[:,mm,c]; T[:,mm,c,1-c]=u[:,1-mm,c]
        return dict(mp=o0/(1+o0),mp1=o1/(1+o1),pB=pB,pD=np.repeat(s.d[:,None],m.R,1),T=T)
    def evfix(s,m,r,raw):
        """log-evidence correction: the engine normalizes with p(flip | m), the model with p(no flip | s)"""
        if not s.side: return 0.
        j=np.nonzero(m.ms>=0)[0]; e0,e1=s.p[s.ix[r][j],0],s.p[s.ix[r][j],1]; f=np.log1p(e0-e1)-np.log1p(e1-e0); return raw[:,m.ms[j]]@f+np.log1p(e1-e0).sum()
    def save(s,f): np.savez(f,p=s.p,b0=s.b0,b=s.b,d=s.d,t=s.t,p0=s.p0)
    def load(s,f): z=np.load(f); [setattr(s,k,z[k]) for k in ('p','b0','b','d','t')]; return s
def kicks(C,sk):
    """counts C[class][m][before][after] -> (kick, no kick) by true value s and parity before"""
    K=np.empty((len(C),2,2)); N=np.empty((len(C),2,2))
    for x in (0,1):
        for c in (0,1): K[:,x,c]=C[:,1-x,c,1-c]; N[:,x,c]=C[:,x,c,c]
    o=~sk; K[o]=K[o].sum(1,keepdims=True); N[o]=N[o].sum(1,keepdims=True); return K,N
def estep5(pr,M,data,rng,nb,leak,kw,labels=False,evw=1.,labw=0.):
    nq=len(pr.b); nc=len(pr.p); A=dict(p=np.zeros((nc,2)),n=np.zeros((nc,2)),b0=np.zeros((nq,2)),b=np.zeros((nq,2)),d=np.zeros((nq,2)),t=np.zeros((len(pr.t),2,2,2))); ev=tot=dead=nll=0
    for r,(D,O,Q) in data.items():
        m=M[r]; ix=rng.choice(len(D),min(nb,len(D)),replace=False); raw=Q[ix] if pr.side else None; l,e,c,oc=m.run(D[ix],raw=raw,learn=True,blind=not leak,occ=True,labels=O[ix] if labels else None,evw=evw,labw=labw,**kw,**pr.args(m,r)); ok=e>-1e299; e=e+pr.evfix(m,r,Q[ix]); n=int(ok.sum()); dead+=len(ix)-n; ev+=e[ok].sum(); tot+=n; nll+=np.minimum(np.logaddexp(0,-np.where(O[ix],1,-1)*l)[ok],14).sum()
        x=np.zeros((len(m.mech),2)); x[:,0]=n
        if raw is not None: j=np.nonzero(m.ms>=0)[0]; z=raw[ok].sum(0)[m.ms[j]]; x[j,1]=z; x[j,0]=n-z
        np.add.at(A['p'],pr.ix[r],c['err']); np.add.at(A['n'],pr.ix[r],x)
        if leak:
            o=oc[ok].sum(0).astype(float); act=m.pB>0; A['b0'][:,0]+=c['birth'][:,0]*act[:,0]; A['b0'][:,1]+=n*act[:,0]; A['b'][:,0]+=(c['birth']*act)[:,1:].sum(1); A['b'][:,1]+=((evw*n-o[:,:-1])*act[:,1:]).sum(1); A['d'][:,0]+=c['back'][:,1:].sum(1); A['d'][:,1]+=(c['back']+c['stay'])[:,1:].sum(1); np.add.at(A['t'],pr.kx[r],c['kick'][:m.np])
    return A,ev/tot,dead,nll/tot,tot
def mstep5(pr,A,g,leak):
    pr.S=A if pr.S is None else {k:(1-g)*pr.S[k]+g*A[k] for k in A}; S=pr.S; f=pr.W; q0=np.maximum(pr.p0,1e-4); c,n=S['p']*f,S['n']*f; one=~pr.sc
    e1=(c[:,0]+5*q0)/(c[:,0]+n[:,1]-c[:,1]+5); e0=(c[:,1]+5*q0)/(c[:,1]+n[:,0]-c[:,0]+5); e=np.stack([e0,e1],1); e[one]=((c.sum(1)+5*q0)/(n.sum(1)+5))[one,None]; pr.p=np.clip(e,1e-6,.45)
    if leak:
        pr.b0=np.clip((S['b0'][:,0]*f+1)/(S['b0'][:,1]*f+500),1e-6,.3); pr.b=np.clip((S['b'][:,0]*f+1)/(S['b'][:,1]*f+1000),1e-6,.1); pr.d=np.clip((S['d'][:,0]*f+2)/(S['d'][:,1]*f+40),1e-3,.9)
        K,N=kicks(S['t']*f,pr.sk); pr.t=np.clip((K+10)/(K+N+20),.005,.995)
def fit5(S,patch,b,mode,nit,nb,dcut=1e-3,delta=1e-4,rs=RSG,lo=0,hi=20000,seed=0,step=.6,side=SIDE,init=None,log=print,tag='',K=1000):
    M={r:model5(S,patch,b,r) for r in rs}; pr=P5(M,side); leak=mode=='leak'; rng=np.random.default_rng(seed); t0=time.time(); h=[]
    if init: pr.load(init)
    tr={r:data(S,patch,b,r,lo,hi) for r in rs}
    for it in range(nit):
        A,ev,dead,nll,_=estep5(pr,M,tr,rng,nb,leak,dict(K=K,dcut=dcut,delta=delta)); mstep5(pr,A,(it+1)**-step if it else 1.,leak); h.append(round(ev,3))
    log(json.dumps(dict(S=S,patch=patch,basis=b,mode=mode,side=side,tag=tag,time=round(time.time()-t0),sum=round(float(pr.p[pr.ix[rs[-1]]].mean(1).sum()/M[rs[-1]].R),4),ev=h[-3:],dead=dead if nit else 0)),flush=True); return pr,M
lgt=lambda p:np.log(p/(1-p)); sig=lambda x:1/(1+np.exp(-x))
def ltrain5(S,patch,b,mode,pr,M,steps,nb,rs=RSG,lo=0,hi=20000,**k): return adam(mode,pr,M,{r:data(S,patch,b,r,lo,hi) for r in rs},steps,nb,**k)
def adam(mode,pr,M,tr,steps,nb,lr=.05,evw=.02,dcut=2e-4,delta=2e-5,seed=1,log=print,every=20,labw=1.,K=1000):
    leak=mode=='leak'; rng=np.random.default_rng(seed); names=['p']+(['b0','b','d','t'] if leak else []); th={k:lgt(np.clip(getattr(pr,k),1e-7,1-1e-7)) for k in names}; m1={k:0*v for k,v in th.items()}; m2={k:0*v for k,v in th.items()}; avg={k:0*v for k,v in th.items()}; na=0; t0=time.time(); hist=[]; evs=[]
    def put(th):
        for k in names: setattr(pr,k,sig(th[k]))
    for it in range(steps):
        put(th); A,ev,dead,nll,n=estep5(pr,M,tr,rng,nb,leak,dict(K=K,dcut=dcut,delta=delta),True,evw,labw); hist.append(nll); evs.append(ev); g={}
        c,q=A['p'],evw*A['n']; one=~pr.sc; G=np.stack([c[:,1]-pr.p[:,0]*(c[:,1]+q[:,0]-c[:,0]),c[:,0]-pr.p[:,1]*(c[:,0]+q[:,1]-c[:,1])],1); G[one]=(c.sum(1)-pr.p[:,0]*q.sum(1))[one,None]; g['p']=G
        if leak:
            g['b0']=A['b0'][:,0]-evw*A['b0'][:,1]*pr.b0; g['b']=A['b'][:,0]-pr.b*A['b'][:,1]; g['d']=A['d'][:,0]-pr.d*A['d'][:,1]; kk,kn=kicks(A['t'],pr.sk); g['t']=kk-pr.t*(kk+kn)
        for k in names:
            x=g[k]/n*1e3; m1[k]=.9*m1[k]+.1*x; m2[k]=.99*m2[k]+.01*x*x; th[k]=th[k]+lr*(m1[k]/(1-.9**(it+1)))/(np.sqrt(m2[k]/(1-.99**(it+1)))+.3)
            if it>=steps//2: avg[k]+=th[k]
        na+=it>=steps//2
        if (it+1)%every==0: log(it+1,round(time.time()-t0),'nll %.4f ev %.3f'%(np.mean(hist[-every:]),np.mean(evs[-every:])),flush=True)
    put({k:v/na for k,v in avg.items()}); return pr
def eval5(S,patch,b,mode,pr,M,rs=RSG,lo=20000,hi=25000,vd=1e-4,tag='',log=print,K=1000,ref=None):
    out={}; G={k:0 for k in DECS}; t0=time.time(); tr=0
    for r in rs:
        D,O,Q=data(S,patch,b,r,lo,hi); l,e=M[r].run(D,raw=Q if pr.side else None,K=K,dcut=vd,delta=vd/10,blind=mode!='leak',**pr.args(M[r],r)); e=e+pr.evfix(M[r],r,Q); out[r]=((l>0)!=O,l,e); tr+=len(D)*r
        for k,d in DECS.items(): G[k]+=int((pred(S,patch,b,r,d,lo,hi)!=O).sum())
    f=sum(int(v[0].sum()) for v in out.values()); o=dict(patch=patch,b=b,mode=mode,side=pr.side,tag=tag,fails=f,exp=round(float(sum((1/(1+np.exp(np.abs(v[1])))).sum() for v in out.values()))),ev=round(float(np.mean([np.maximum(v[2],-1e3).mean() for v in out.values()])),4),us=round((time.time()-t0)/tr*1e6),google=G)
    log(json.dumps(o),flush=True); return out,o
if __name__=='__main__':
    S,patch,b,mode,nit,nb=sys.argv[1:7]; o=dict(x.split('=') for x in sys.argv[7:]); g=lambda k,d:type(d)(eval(o[k])) if k in o else d
    pr,M=fit5(S,patch,b,mode,int(nit),int(nb),tag=' '.join(sys.argv[5:]),init=o.get('init'),dcut=g('dc',1e-3),delta=g('dc',1e-3)/10,K=g('K',1000)); 
    if 'save' in o: pr.save(o['save']+'.npz')
    if g('ev0',1): eval5(S,patch,b,mode,pr,M,tag='label-free '+' '.join(sys.argv[5:]),vd=g('vd',1e-4),K=g('K',1000),hi=20000+g('nv',5000))
    if g('steps',0):
        pr=ltrain5(S,patch,b,mode,pr,M,g('steps',0),g('lnb',100),lr=g('lr',.05),evw=g('evw',.02),dcut=g('ldc',2e-4),delta=g('ldc',2e-4)/10,K=g('K',1000)); 
        if 'save' in o: pr.save(o['save']+'_lab.npz')
        eval5(S,patch,b,mode,pr,M,tag='labels '+' '.join(sys.argv[5:]),vd=g('vd',1e-4),K=g('K',1000),hi=20000+g('nv',5000))
