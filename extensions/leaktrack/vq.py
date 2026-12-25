"""Joint events: an ordinary fault on qubit q2 and the start of a leak on qubit q in the same round.
Each event is a virtual qubit that lives for one round, kicks both qubits, and hands the leak over to q with chance h. All its numbers are learned by the same EM."""
import sys,os; os.environ['SIDE']='0'
from gev import *
def addev(m,ev):
    """m: packed model, ev: list of (q, q2) in model numbering"""
    nu=m.nq; grp=dict(m.grp); par={}
    for e,(q,q2) in enumerate(ev):
        par[nu+e]=q
        for r in range(m.R):
            v=list(m.grp.get((q,r),[]))+(list(m.grp.get((q2,r),[])) if q2 is not None else [])
            if v and m.grp.get((q,r)): grp[(nu+e,r)]=v
    n=nu+len(ev); b=LT5(m.nd,[(list(D),o,p) for D,o,p in m.mech],grp,n,m.R,m.lay,np.full(n,1e-3),np.full(n,20.),parent=par); b.key=m.key; b=b.prep()
    for k in ('xyz','last','order','nmeas'): setattr(b,k,getattr(m,k))
    b.ids=np.concatenate([m.ids,-1-np.arange(len(ev))]); b.ck=list(m.ck); assert [(tuple(x[0]),x[1]) for x in b.mech]==[(tuple(x[0]),x[1]) for x in m.mech]
    km={}; pq0,pr0,pp0=m.ip[9],m.ip[10],m.ip[8]; pq,pr,pp=b.ip[9],b.ip[10],b.ip[8]; edge=3
    for i in range(m.nd):
        for p in range(pp0[i],pp0[i+1]): km[(int(pq0[p]),int(pr0[p]),i)]=p
    when=lambda l:('s',l) if l<edge else (('e',m.last-l) if m.last-l<edge else ('b',0)); b.kk=[None]*b.np
    for i in range(b.nd):
        for p in range(pp[i],pp[i+1]):
            q,r=int(pq[p]),int(pr[p]); b.kk[p]=m.kk[km[(q,r,i)]] if q<nu else (q,when(r),float(m.xyz[i,0]),float(m.xyz[i,1]),int(m.xyz[i,2])-r)
    b.prep5(list(m.ms),np.full(max(b.np,1),-1)); b.nu=nu; b.ev=ev; return b
class PV:
    """parameters: the old ones plus, per event, its rate and the chance that the leak goes on"""
    def __init__(s,M,old,ev,b0=.005,h0=.3):
        s.o=P5(M,False); merge2(s.o,old); s.ev=ev; s.nu=len(old.b); s.h=np.full(len(ev),h0); s.o.b[s.nu:]=b0; s.o.b0[s.nu:]=b0; s.o.d[s.nu:]=1.
    def args(s,m,r):
        a=s.o.args(m,r); H=np.zeros((m.nq,m.nq))
        for e,(q,_) in enumerate(s.ev): H[s.nu+e,q]=s.h[e]
        a['H']=H; return a
def merge2(pr,old):
    for k,i in old.ci.items():
        if k in pr.ci: pr.p[pr.ci[k]]=old.p[i]
    n=len(old.b); pr.b0[:n],pr.b[:n],pr.d[:n]=old.b0,old.b,old.d
    for k,i in old.ki.items():
        if k in pr.ki: pr.t[pr.ki[k]]=old.t[i]
def estep(pv,M,tr,rng,nb,kw):
    pr=pv.o; nq=len(pr.b); nc=len(pr.p); A=dict(p=np.zeros((nc,2)),n=np.zeros((nc,2)),b0=np.zeros((nq,2)),b=np.zeros((nq,2)),d=np.zeros((nq,2)),t=np.zeros((len(pr.t),2,2,2)),h=np.zeros((len(pv.ev),2))); ev=tot=0
    for r,(D,O,Q) in tr.items():
        m=M[r]; ix=rng.choice(len(D),min(nb,len(D)),replace=False); l,e,c,oc=m.run(D[ix],learn=True,occ=True,blind=False,**kw,**pv.args(m,r)); ok=e>-1e299; n=int(ok.sum()); ev+=e[ok].sum(); tot+=n
        x=np.zeros((len(m.mech),2)); x[:,0]=n; np.add.at(A['p'],pr.ix[r],c['err']); np.add.at(A['n'],pr.ix[r],x)
        o=oc[ok].sum(0).astype(float); act=m.pB>0; A['b0'][:,0]+=c['birth'][:,0]*act[:,0]; A['b0'][:,1]+=n*act[:,0]; A['b'][:,0]+=(c['birth']*act)[:,1:].sum(1); A['b'][:,1]+=((n-o[:,:-1])*act[:,1:]).sum(1); A['d'][:,0]+=c['back'][:,1:].sum(1); A['d'][:,1]+=(c['back']+c['stay'])[:,1:].sum(1); np.add.at(A['t'],pr.kx[r],c['kick'][:m.np])
        for i,(q,_) in enumerate(pv.ev): A['h'][i]+=c['hop'][pv.nu+i,q]
    return A,ev/tot
def mstep(pv,A,g):
    pr=pv.o; h=A.pop('h'); mstep5(pr,A,g,True); pr.d[pv.nu:]=1.; pv.Sh=h if not hasattr(pv,'Sh') else (1-g)*pv.Sh+g*h; f=pr.W; pv.h=np.clip((pv.Sh[:,0]*f+.5)/(pv.Sh[:,1]*f+2),1e-4,.98)
def cas(m,D,a,levels=((1e-3,1000,3.),(1e-4,1000,0.)),flo=1e-3):
    n=len(D); l=np.zeros(n); e=np.zeros(n); k=np.arange(n)
    for dc,K,t in levels:
        x,y=m.run(D[k],K=K,dcut=dc,delta=dc/10,flo=flo,**a)[:2]; l[k]=x; e[k]=y; k=k[np.abs(x)<t]
        if not len(k): break
    return l,e
