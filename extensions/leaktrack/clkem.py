"""EM with a clock: all rates of a finished model go on learning, and every error class also learns how its rate depends on the round number. No labels, shots 0..19999.
clkem.py sample basis in.pkl out.pkl rounds its shots_per_file [flat: control, the same steps without a clock]"""
import sys; A_=sys.argv[1:]; sys.argv=['x']
from pairx import *; import clock
S,b,start,out,rs,its,nb=A_[0],A_[1],A_[2],A_[3],[int(x) for x in A_[4].split(',')],int(A_[5]),int(A_[6]); FLAT=len(A_)>7 and A_[7]=='flat'
log=lambda *a:print(*a,flush=True); t0=time.time(); fit=fitof(S,b); z=pickle.load(open(start,'rb')); pv,M,isx=loadany(S,b,rs,z,fit); pr=pv.o; pr.S=None
if hasattr(pv,'Sh'): del pv.Sh
tr={r:data(S,P,b,r,0,20000) for r in rs}; T=max(rs)+2; keys={}; tab=dict(z.get('clock',{})); clock.wrap(pv,tab); kw=dict(K=1000,dcut=1e-4,delta=1e-5); rng=np.random.default_rng(11)
W={}
for r in rs: # which (class, round) every mechanism belongs to
    m=M[r]; t=clock.when(m); q=np.full(len(m.mech),-1)
    for j,k in enumerate(m.ck):
        if k[0]=='x' or k[0]==('b',0): q[j]=keys.setdefault(k,len(keys))
    W[r]=(q,t)
nk=len(keys); SN=SX=None; v=0.
def estep_clock():
    nq=len(pr.b); nc=len(pr.p); A=dict(p=np.zeros((nc,2)),n=np.zeros((nc,2)),b0=np.zeros((nq,2)),b=np.zeros((nq,2)),d=np.zeros((nq,2)),t=np.zeros((len(pr.t),2,2,2)),h=np.zeros((len(pv.ev),2))); ev=tot=0; N=np.zeros((nk,T)); X=np.zeros((nk,T))
    for r,(D,O,Q) in tr.items():
        m=M[r]; ix=rng.choice(len(D),nb,replace=False); a=pv.args(m,r); f=clock.factor(m,pv.table); l,e,c,oc=[],[],None,0.
        for i in range(0,nb,500):
            l1,e1,c1,o1=m.run(D[ix[i:i+500]],learn=True,occ=True,blind=False,**kw,**a); ok=e1>-1e299; ev+=e1[ok].sum(); tot+=int(ok.sum()); oc=oc+o1[ok].sum(0).astype(float); n1=int(ok.sum())
            if c is None: c={k:np.array(v,float) for k,v in c1.items() if k!='n'}; n=n1
            else: [c.__setitem__(k,c[k]+c1[k]) for k in c]; n+=n1
        x=np.zeros((len(m.mech),2)); x[:,0]=n*f; np.add.at(A['p'],pr.ix[r],c['err']); np.add.at(A['n'],pr.ix[r],x); q,t=W[r]; g=q>=0; np.add.at(N,(q[g],t[g]),c['err'].sum(1)[g]); np.add.at(X,(q[g],t[g]),n)
        act=m.pB>0; A['b0'][:,0]+=c['birth'][:,0]*act[:,0]; A['b0'][:,1]+=n*act[:,0]; A['b'][:,0]+=(c['birth']*act)[:,1:].sum(1); A['b'][:,1]+=((n-oc[:,:-1])*act[:,1:]).sum(1); A['d'][:,0]+=c['back'][:,1:].sum(1); A['d'][:,1]+=(c['back']+c['stay'])[:,1:].sum(1); np.add.at(A['t'],pr.kx[r],c['kick'][:m.np])
        for i,(qq,_) in enumerate(pv.ev): A['h'][i]+=c['hop'][pv.nu+i,qq]
    return A,N,X,ev/tot
def save(it):
    q=pack(pv,z['ev'],rs); q['kind']=z.get('kind','old'); q['cl']=z.get('cl',{}); q['isx']=isx; q['it']=it
    if not FLAT: q['clock']=dict(pv.table)
    pickle.dump(q,open(out,'wb'))
log('set up %.0f s, bulk classes %d'%(time.time()-t0,nk))
for it in range(its):
    A,N,X,e=estep_clock(); g=1. if it==0 else max((it+1)**-.7,.15); mstep(pv,A,g); pr.d[pv.nu:]=1.; fixF(pr); SN=N if SN is None else (1-g)*SN+g*N; SX=X if SX is None else (1-g)*SX+g*X; v=1. if it==0 else (1-g)**2*v+g*g; nw=0; dev=0.; tab={}
    if not FLAT:
        for k,i in keys.items():
            n,x=SN[i]/v,SX[i]/v; p=n.sum()/max(x.sum(),1); f,vv,zz=clock.shrink(n,x*p)
            if vv>0: tab[k]=f; nw+=1; dev+=p*np.sqrt(vv)
        clock.wrap(pv,tab)
    log('%2d evidence %.4f | classes with a clock %d (rate times depth %.4f per round) | %.0f s'%(it,e,nw,dev,time.time()-t0)); save(it)
