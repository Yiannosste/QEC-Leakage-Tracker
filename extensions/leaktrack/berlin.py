"""ibm_berlin memory runs (Lange et al., Zenodo 23335425): model, tied parameters and label-free EM of the leak decoder.
The data have no circuit file, only detection events and a calibrated error model. The error model gives the list of error classes (its rates are only the start values), the patch geometry gives the leak kicks.
Split of Lange et al. (seed 42): train = learning, val = choices, test = scored once (berlin_test.py)."""
import os,sys,time,json,pickle,copy
os.environ.setdefault('EXT_OUT','.'); sys.path.insert(0,os.environ.get('LANGE_REPO','modular-gnn-rnn-decoder'))  # LT_DATA = folder with ibm_berlin, LANGE_REPO = clone of github.com/LangeMoritz/modular-gnn-rnn-decoder
import numpy as np
from lt2 import dem_mechs; from lt5 import LT5; from lt11 import as11
from common import load_run,part_indices,patch_layout,T_of
from gnnrnn.data import IBM_PATCHES
RUNS=[5,10,20,30,50]; EDGE=2
os.makedirs('berlin',exist_ok=True)
def geo(P):
    anc,xt=IBM_PATCHES[P]; nb={}
    for c,q in enumerate(anc):
        for n in (q-1,q+1,q-10,q+10): nb.setdefault(n,[]).append(c)
    return anc,xt,sorted(q for q,cs in nb.items() if len(cs)>=2),nb
def when(t,T): return ('s',t) if t<EDGE else (('e',T-t) if T-t<EDGE else ('b',0))
def classes(P):
    """every error class of the shipped models of all run lengths: {(when, shape, observable): mean rate}. when = start round next to an edge, or bulk"""
    acc={}; cnt={}
    for T in RUNS:
        _,_,dem=load_run(f'T{T}',P); lay=patch_layout(P,f'T{T}')
        for (d,o),p in dem_mechs(dem).items():
            t0=min(lay[x,1] for x in d); k=(when(t0,T),tuple(sorted((int(lay[x,0]),int(lay[x,1]-t0)) for x in d)),o); acc[k]=acc.get(k,0)+p
        for t in range(T+1): cnt[when(t,T)]=cnt.get(when(t,T),0)+1
    return {k:v/cnt[k[0]] for k,v in acc.items()}
def support(P,cl):
    """data qubits whose X error flips the logical bit: read from the bulk classes, checked against the X checks"""
    anc,xt,data,nb=geo(P); w={}
    for (wh,sh,o),p in cl.items():
        if wh==('b',0): w[sh]=w.get(sh,0)+(p if o else -p)
    sup={q for q in data if w.get(tuple((c,0) for c in sorted(c for c in nb[q] if c not in xt)),-1)>0}
    bad=[c for c in xt if sum(c in nb[q] for q in sup)%2]
    return sup,bad
def model(P,T,cl,extra=(),qual=None):
    """extra: more classes {(shape, observable): rate} (found pairs, twins). qual: options of the leak kicks"""
    qual=qual or {}; anc,xt,data,nb=geo(P); sup=set(qual['sup']); lay0=patch_layout(P,f'T{T}'); nd=len(lay0); xy=np.array([(anc[c]//10,anc[c]%10) for c in range(len(anc))]); d5=len(anc)>10
    best=None
    for sw in (0,1,2,3):
        u=xy[lay0[:,0]]; a,b=[(u[:,0],u[:,1]),(u[:,1],u[:,0]),(u[:,0]+u[:,1],u[:,0]-u[:,1]),(u[:,0]-u[:,1],u[:,0]+u[:,1])][sw]
        key=np.lexsort((b,a,lay0[:,1])); m=build(P,T,cl,extra,qual,key,lay0,anc,xt,data,nb,sup)
        if best is None or m.mean_width<best.mean_width: best=m; best.sw=sw
    b=best; b.prep(); b.prep5(); return b
def build(P,T,cl,extra,qual,key,lay0,anc,xt,data,nb,sup):
    nd=len(lay0); pos=np.empty(nd,int); pos[key]=np.arange(nd); did={(int(c),int(r)):int(pos[i]) for i,(c,r) in enumerate(lay0)}; mech={}; ck={}
    def put(wh,sh,o,p,name):
        for t in range(T+1):
            if wh is not None and when(t,T)!=wh: continue
            D=[did.get((c,t+dt)) for c,dt in sh]
            if any(x is None for x in D): continue
            k=(tuple(sorted(D)),o)
            if k in mech: continue
            mech[k]=max(p,1e-7); ck[k]=name
    for (wh,sh,o),p in cl.items(): put(wh,sh,o,p,(wh,sh,o))
    for (sh,o),p in dict(extra).items(): put(None,sh,o,p,('x',sh,o))
    nq=len(data)+len(anc); grp={}; R=T; bit=lambda c,r:(1<<did[c,r]) if (c,r) in did else 0
    for r in range(R):
        for i,q in enumerate(data):
            cs=nb[q]; v=[bit(c,r)^bit(c,r+1) for c in cs]; z=[c for c in cs if c not in xt]; x=[c for c in cs if c in xt]
            v.append(sum(bit(c,r+1) for c in z)|((1<<nd) if q in sup else 0)); v.append(sum(bit(c,r+1) for c in x)); grp[i,r]=[w for w in v if w]
        for c in range(len(anc)):
            v=[bit(c,r)^bit(c,r+1)]
            if qual.get('hook'): # a leaked check qubit also kicks the data qubits around it
                for q in data:
                    if c in nb[q]:
                        s=[e for e in nb[q] if (e in xt)!=(c in xt)]; v.append(sum(bit(e,r+1) for e in s)|((1<<nd) if (q in sup and c in xt) else 0))
            grp[len(data)+c,r]=[w for w in v if w]
    lay=lay0[key,1].astype(int); mm=[(list(D),o,p) for (D,o),p in mech.items()]
    m=LT5(nd,mm,grp,nq,R,lay,np.full(nq,1e-3),np.full(nq,20.)); m.key=key; m.ck=[ck[tuple(D),o] for D,o,p in m.mech]; m.TT=T; m.lab=lay0[key]
    pp=m.ip[8]; pq=m.ip[9]; pr=m.ip[10]; m.kk=[]
    for i in range(nd):
        for p in range(pp[i],pp[i+1]): m.kk.append((int(pq[p]),int(lay0[key[i],0]),int(lay[i]-pr[p]),when(int(pr[p]),T) if lay[i]>=T or pr[p]==0 else 'b'))
    m.isd=np.arange(nq)<len(data); return m
class Par:
    """tied parameters: rate per error class, birth of a leak (first round / later) and return per qubit, t = chance that the pivot detector is odd after the kick, per (kick, parity before)"""
    def __init__(s,M):
        s.ci={}; s.ki={}; p0=[]
        for m in M.values():
            for k,x in zip(m.ck,m.mech):
                if k not in s.ci: s.ci[k]=len(p0); p0.append(x[2])
            for k in m.kk: s.ki.setdefault(k,len(s.ki))
        s.ix={T:np.array([s.ci[k] for k in m.ck]) for T,m in M.items()}; s.kx={T:np.array([s.ki[k] for k in m.kk],int) for T,m in M.items()}
        nq=next(iter(M.values())).nq; s.p0=np.array(p0); s.p=s.p0.copy(); s.b0={T:np.full(nq,2e-3) for T in M}; s.b=np.full(nq,1e-3); s.d=np.full(nq,.05); s.t=np.full((len(s.ki),2),.5); s.S=None; s.W=4.
    def args(s,m):
        T=m.TT; pB=np.repeat(s.b[:,None],m.R,1); pB[:,0]=s.b0[T]; pB=np.where(m.pB>0,pB,0); u=s.t[s.kx[T]]; return dict(mp=s.p[s.ix[T]],pB=pB,pD=np.repeat(s.d[:,None],m.R,1),T=np.stack([1-u,u],2))
    def state(s): return dict(ci=s.ci,ki=s.ki,p=s.p,b0=s.b0,b=s.b,d=s.d,t=s.t)
    def load(s,z):
        for k,i in s.ci.items():
            if k in z['ci']: s.p[i]=z['p'][z['ci'][k]]
        for k,i in s.ki.items():
            if k in z['ki']: s.t[i]=z['t'][z['ki'][k]]
        if len(z['b'])==len(s.b): s.b,s.d=z['b'].copy(),z['d'].copy(); s.b0={T:(z['b0'].get(T,z['b0'][max(z['b0'])]) if isinstance(z['b0'],dict) else z['b0']).copy() for T in s.b0}
        return s
def estep(pr,M,data,rng,nb,leak,kw,thr=1,labels=None,evw=1.,labw=0.):
    nq=len(pr.b); A=dict(p=np.zeros((len(pr.p),2)),b0={T:np.zeros((nq,2)) for T in M},b=np.zeros((nq,2)),d=np.zeros((nq,2)),t=np.zeros((len(pr.t),2,2))); ev=tot=dead=nll=0
    for T,(D,O) in data.items():
        m=M[T]; n0=nb[T] if isinstance(nb,dict) else nb; ix=rng.choice(len(D),min(n0,len(D)),replace=False)
        l,e,c,oc=m.run(D[ix],learn=True,blind=not leak,occ=True,threads=thr,labels=O[ix] if labels else None,evw=evw,labw=labw,**kw,**pr.args(m)); ok=e>-1e299; n=int(ok.sum()); dead+=len(ix)-n; ev+=e[ok].sum(); tot+=n
        nll+=np.minimum(np.logaddexp(0,-np.where(O[ix],1,-1)*l)[ok],14).sum()
        np.add.at(A['p'][:,0],pr.ix[T],c['err'].sum(1)); np.add.at(A['p'][:,1],pr.ix[T],evw*n)
        if leak:
            o=oc[ok].sum(0).astype(float); act=m.pB>0; A['b0'][T][:,0]+=c['birth'][:,0]*act[:,0]; A['b0'][T][:,1]+=evw*n*act[:,0]; A['b'][:,0]+=(c['birth']*act)[:,1:].sum(1); A['b'][:,1]+=((evw*n-o[:,:-1])*act[:,1:]).sum(1); A['d'][:,0]+=c['back'][:,1:].sum(1); A['d'][:,1]+=(c['back']+c['stay'])[:,1:].sum(1); np.add.at(A['t'],pr.kx[T],c['kick'][:m.np].sum(1))
    return A,ev/tot,dead,nll/tot,tot
def mstep(pr,A,g,leak):
    mx=lambda x,y:{T:mx(x[T],y[T]) for T in x} if isinstance(x,dict) else (1-g)*x+g*y; pr.S=A if pr.S is None else {k:mx(pr.S[k],A[k]) for k in A}; S=pr.S; f=pr.W
    pr.p=np.clip((S['p'][:,0]*f+5*np.minimum(np.maximum(pr.p0,1e-5),.05))/(S['p'][:,1]*f+5),1e-7,.49)
    if leak: pr.b0={T:np.clip((v[:,0]*f+1)/(v[:,1]*f+500),1e-6,.7) for T,v in S['b0'].items()}; pr.b=np.clip((S['b'][:,0]*f+1)/(S['b'][:,1]*f+1000),1e-6,.3); pr.d=np.clip((S['d'][:,0]*f+2)/(S['d'][:,1]*f+40),1e-3,.95); pr.t=np.clip((S['t'][:,:,1]*f+10)/(S['t'].sum(2)*f+20),.003,.997)
lgt=lambda p:np.log(p/(1-p)); sig=lambda x:1/(1+np.exp(-x))
def adam(pr,M,tr,steps,nb,lr=.05,evw=.02,dcut=2e-4,seed=1,every=50,leak=True,K=1000,thr=1,call=None,log=print,avg_from=.5,T0=0.,eps=.3):
    """learning with labels: the gradient of log P(true logical bit | syndrome) + evw * log P(syndrome) over all log-odds. The second half of the steps is averaged"""
    rng=np.random.default_rng(seed); Ts=list(M); get=lambda:{'p':pr.p,**({'b':pr.b,'d':pr.d,'t':pr.t,**{('b0',T):pr.b0[T] for T in Ts}} if leak else {})}
    th={k:lgt(np.clip(v,1e-7,1-1e-7)) for k,v in get().items()}; m1={k:0*v for k,v in th.items()}; m2={k:0*v for k,v in th.items()}; av={k:0*v for k,v in th.items()}; na=0; h=[]; t0=time.time()
    def put(t):
        for k,v in t.items():
            if isinstance(k,tuple): pr.b0[k[1]]=sig(v)
            else: setattr(pr,k,sig(v))
    for it in range(steps):
        put(th); A,ev,dead,nll,n=estep(pr,M,tr,rng,nb,leak,dict(K=K,dcut=dcut,delta=dcut/10),thr,True,evw,1.); h.append((nll,ev)); g={'p':A['p'][:,0]-pr.p*A['p'][:,1]}
        if leak:
            g['b']=A['b'][:,0]-pr.b*A['b'][:,1]; g['d']=A['d'][:,0]-pr.d*A['d'][:,1]; g['t']=A['t'][:,:,1]-pr.t*A['t'].sum(2)
            for T in Ts: g['b0',T]=A['b0'][T][:,0]-pr.b0[T]*A['b0'][T][:,1]
        s=min(1.,(steps-it)/(.3*steps))*lr
        for k in th:
            x=g[k]/n*1e3; m1[k]=.9*m1[k]+.1*x; m2[k]=.99*m2[k]+.01*x*x; th[k]=np.clip(th[k]+s*(m1[k]/(1-.9**(it+1)))/(np.sqrt(m2[k]/(1-.99**(it+1)))+eps),-16,8)
            if it>=steps*avg_from: av[k]+=th[k]
        na+=it>=steps*avg_from
        if (it+1)%every==0:
            log(it+1,'%.0f s'%(time.time()-t0),'nll %.4f ev %.3f dead %d'%(*np.mean(h[-every:],0),dead),flush=True)
            if call and na: old=th; put({k:v/na for k,v in av.items()}); call(it+1); put(old)
    put({k:v/na for k,v in av.items()}); return pr
_c={}
def shots(P,T,part):
    if (P,T) not in _c: _c[P,T]=load_run(f'T{T}',P)[:2]
    D,O=_c[P,T]; ix=part_indices(D,part); return D[ix],O[ix]
LV=[(1e-3,1000,3.),(1e-4,1000,0.)]
def decode(m,a,D,blind,levels=LV,flo=1e-3,thr=1):
    """two levels: a coarse beam for every shot, a fine one for the doubtful shots"""
    x=as11(m); n=len(D); l=np.zeros(n); e=np.zeros(n); k=np.arange(n)
    for dc,K,t in levels:
        if not len(k): break
        for i in range(0,len(k),1000): j=k[i:i+1000]; u=x.run(D[j],K=K,dcut=dc,delta=dc/10,flo=flo,blind=blind,threads=thr,**a); l[j]=u[0]; e[j]=u[1]
        k=k[np.abs(l[k])<t]
    return l,e
