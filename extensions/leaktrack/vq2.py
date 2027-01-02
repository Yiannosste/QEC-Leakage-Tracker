"""Faults that leave a leak behind. The coincidence table of birthpair.py picks them, one virtual qubit per (fault class, leaking qubit): it lives one round, flips exactly the detectors of the fault, and hands the leak to the qubit with chance h.
vq2.py sample basis its shots out.pkl rounds zmin prefix"""
from vq import *; import vq,glob
def addfault(m,ev):
    """ev: list of (q, (logical, pattern)); pattern as in the class keys: ((x,y,round),...)"""
    nu=m.nq; grp=dict(m.grp); par={}; bit=1<<m.nd; byp={}
    for j,(x,k) in enumerate(zip(m.mech,m.ck)): byp.setdefault((k[1],k[2]),[]).append(x)
    for e,(q,k) in enumerate(ev):
        par[nu+e]=q
        for D,o,p in byp.get(k,[]):
            r=int(min(m.xyz[d,2] for d in D)); v=bit*o
            for d in D: v|=1<<d
            if r+1<m.R and m.grp.get((q,r+1)): grp[(nu+e,r)]=[v]
    n=nu+len(ev); b=LT5(m.nd,[(list(D),o,p) for D,o,p in m.mech],grp,n,m.R,m.lay,np.full(n,1e-3),np.full(n,20.),parent=par); b.key=m.key; b=b.prep()
    for k in ('xyz','last','order','nmeas'): setattr(b,k,getattr(m,k))
    b.ids=np.concatenate([m.ids,-1-np.arange(len(ev))]); b.ck=list(m.ck); assert [(tuple(x[0]),x[1]) for x in b.mech]==[(tuple(x[0]),x[1]) for x in m.mech]
    km={}; pq0,pr0,pp0=m.ip[9],m.ip[10],m.ip[8]; pq,pr,pp=b.ip[9],b.ip[10],b.ip[8]
    for i in range(m.nd):
        for p in range(pp0[i],pp0[i+1]): km[(int(pq0[p]),int(pr0[p]),i)]=p
    b.kk=[None]*b.np
    for i in range(b.nd):
        for p in range(pp[i],pp[i+1]): q,r=int(pq[p]),int(pr[p]); b.kk[p]=m.kk[km[(q,r,i)]] if q<nu else (q,('b',0),0.,0.,0)
    b.prep5(list(m.ms),np.full(max(b.np,1),-1)); b.nu=nu; b.ev=ev; return b
def restore2(S,b,rs,z,fit):
    p='d5_at_q5_5'; old,M0=restore(S,p,b,fit,rs); M={r:addfault(M0[r],z['ev']) for r in rs}; pv=PV(M,old,z['ev']); pr=pv.o; ic={k:i for i,k in enumerate(z['ci'])}; ik={k:i for i,k in enumerate(z['ki'])}
    for k,i in pr.ci.items():
        if k in ic: pr.p[i]=z['p'][ic[k]]
    for k,i in pr.ki.items():
        if k in ik: pr.t[i]=z['t'][ik[k]]
    pr.b0,pr.b,pr.d,pv.h=z['b0'],z['b'],z['d'],z['h']; return pv,M
if __name__=='__main__':
    S,b,its,nb,out,rs,zmin,pre=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],[int(x) for x in sys.argv[6].split(',')],float(sys.argv[7]),sys.argv[8]; p='d5_at_q5_5'
    fit=pickle.load(open(f'gfit/{S}_{p}_{b}_leak_ev.pkl','rb')); old,M0=restore(S,p,b,fit,rs); r=30; m=M0[r]
    tot=lambda k:(lambda g:{q:sum(x[q] for x in g) for q in ('J','B','n')})([pickle.load(open(x,'rb')) for x in sorted(glob.glob(f'innov/{pre}_{k}_*.pkl'))]); R,Q=tot('real'),tot('sim'); s=R['n']/Q['n']; inv={}
    for k,i in zip(m.ck,old.ix[r]): inv[i]=k
    ev={}; nr=r-8
    for q in range(m.nq):
        for d in range(1,4): # fault 2, 1 or 0 rounds before the first sign of the leak
            a,e=R['J'][q,d],Q['J'][q,d]*s; z=(a-e)/np.sqrt(a+e*s+1)
            for k in np.nonzero((z>zmin)&(a>5))[0]: key_=(q,(inv[k][1],inv[k][2])); ev[key_]=ev.get(key_,0)+(a[k]-e[k])/R['n']/nr
    evs=list(ev); print('events',len(evs),'sum of rates %.5f'%sum(ev.values()),'leaking qubits',sorted({int(m.ids[q]) for q,_ in evs}),flush=True); t=time.time()
    M={r:addfault(M0[r],evs) for r in rs}; pv=PV(M,old,evs); pr=pv.o; nu=pv.nu; pr.b[nu:]=pr.b0[nu:]=[ev[k] for k in evs]; pv.h[:]=.8
    for k,i in pr.ki.items():
        if k[0]>=nu: pr.t[i]=.98
    tr={r:data(S,p,b,r,0,20000) for r in rs}; rng=np.random.default_rng(5); kw=dict(K=1000,dcut=3e-4,delta=3e-5)
    for it in range(its):
        A,e=estep(pv,M,tr,rng,nb,kw); mstep(pv,A,(it+1)**-.6 if it else 1.)
        for k,i in pr.ki.items():
            if k[0]>=nu: pr.t[i]=.98
        print('%2d ev %.3f | events: sum of rates %.5f mean chance that the leak goes on %.2f | %.0f s'%(it,e,pr.b[nu:].sum(),(pr.b[nu:]*pv.h).sum()/pr.b[nu:].sum() if len(evs) else 0,time.time()-t),flush=True)
    pickle.dump(dict(p=pr.p,b0=pr.b0,b=pr.b,d=pr.d,t=pr.t,h=pv.h,ci=list(pr.ci),ki=list(pr.ki),ev=evs,rs=rs),open(out,'wb'))
    for i in np.argsort(-pr.b[nu:])[:12]: q,k=evs[i]; print('   leak of',int(m.ids[q]),'after',[(int(round(x)),int(round(y)),z) for x,y,z in k[1]],'rate %.5f goes on %.2f'%(pr.b[nu+i],pv.h[i]))
