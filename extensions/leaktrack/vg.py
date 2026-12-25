"""EM with leaks that are born in CZ gates (patterns from the circuit, gate.py).
vg.py sample basis out.pkl rounds screen_steps screen_shots its shots eta keep [start.pkl]
All visible gates start at the same small rate. After the screening only gates above `keep` (per round) stay."""
from gate import *
P='d5_at_q5_5'
def circ(S,b,r): return stim.Circuit.from_file(path(S,P,b,r)+'/circuit_noisy_si1000.stim')
def addgate(m,E,evs):
    nu=m.nq; mp={int(q):i for i,q in enumerate(m.ids)}; grp=dict(m.grp); par={}; piv={}
    for e,g in enumerate(evs):
        par[nu+e]=mp[g[0]]
        for r,(U,F) in E[g].items():
            if F and F!=1<<m.nd: grp[(nu+e,r)]=list(U)+[F]; piv[(nu+e,r)]=(F&-F).bit_length()-1
    n=nu+len(evs); b=LT5(m.nd,[(list(D),o,p) for D,o,p in m.mech],grp,n,m.R,m.lay,np.full(n,1e-3),np.full(n,20.),parent=par); b.key=m.key; b=b.prep()
    for k in ('xyz','last','order','nmeas'): setattr(b,k,getattr(m,k))
    b.ids=np.concatenate([m.ids,-1-np.arange(len(evs))]); b.ck=list(m.ck); assert [(tuple(x[0]),x[1]) for x in b.mech]==[(tuple(x[0]),x[1]) for x in m.mech]
    km={}; pq0,pr0,pp0=m.ip[9],m.ip[10],m.ip[8]; pq,pr,pp=b.ip[9],b.ip[10],b.ip[8]
    for i in range(m.nd):
        for p in range(pp0[i],pp0[i+1]): km[(int(pq0[p]),int(pr0[p]),i)]=p
    b.kk=[None]*b.np
    for i in range(b.nd):
        for p in range(pp[i],pp[i+1]):
            q,r=int(pq[p]),int(pr[p]); b.kk[p]=m.kk[km[(q,r,i)]] if q<nu else ((('g',)+evs[q-nu],'F') if i==piv[(q,r)] else (('g',)+evs[q-nu],'U',float(m.xyz[i,0]),float(m.xyz[i,1]),int(m.xyz[i,2])-r))
    b.prep5(list(m.ms),np.full(max(b.np,1),-1)); b.nu=nu; return b
def setup(S,b,rs,evs,fit,E=None):
    """evs None: every gate and side whose pattern can be told from a plain leak"""
    old,M0=restore(S,P,b,fit,rs); E=E or ({r:gate_events(circ(S,b,r),M0[r]) for r in rs} if evs is None or len(evs) else {r:{} for r in rs})
    if evs is None: evs=[g for g in E[rs[0]] if any(F and F!=1<<M0[rs[0]].nd for r,(U,F) in E[rs[0]][g].items() if 0<r<rs[0]-1)]
    M={r:addgate(M0[r],E[r],evs) for r in rs}; mp={int(q):i for i,q in enumerate(M0[rs[0]].ids)}; pv=PV(M,old,[(mp[g[0]],g) for g in evs]); return pv,M,M0,old,E,evs
def fixF(pr):
    for k,i in pr.ki.items():
        if k[1]=='F': pr.t[i]=.98
def loadg(S,b,rs,z,fit):
    pv,M,M0,old,E,evs=setup(S,b,rs,z['ev'],fit); pr=pv.o; ic={k:i for i,k in enumerate(z['ci'])}; ik={k:i for i,k in enumerate(z['ki'])}
    for k,i in pr.ci.items():
        if k in ic: pr.p[i]=z['p'][ic[k]]
    for k,i in pr.ki.items():
        if k in ik: pr.t[i]=z['t'][ik[k]]
    pr.b0,pr.b,pr.d,pv.h=z['b0'].copy(),z['b'].copy(),z['d'].copy(),z['h'].copy(); fixF(pr); return pv,M
lo=lambda x:np.log(x/(1-x)); si=lambda x:1/(1+np.exp(-x)); mix=lambda a,b_,eta,cl:np.clip(si(lo(np.clip(a,1e-9,1-1e-9))+eta*(lo(np.clip(b_,1e-9,1-1e-9))-lo(np.clip(a,1e-9,1-1e-9)))),*cl)
def em(pv,M,tr,its,nb,eta,seed,log,names,floor=.2,kw=dict(K=1000,dcut=3e-4,delta=3e-5),every=5,step0=1.):
    pr=pv.o; rng=np.random.default_rng(seed); t=time.time(); hist=[]; pr.S=None
    if hasattr(pv,'Sh'): del pv.Sh
    for it in range(its):
        o={k:getattr(pr,k).copy() for k in ('p','b0','b','d','t')}; h0=pv.h.copy(); A,e=estep(pv,M,tr,rng,nb,kw); g=step0 if it==0 else max((it+1)**-.6,floor if it<its*.6 else 0); mstep(pv,A,g)
        if eta!=1:
            for k,cl in (('p',(1e-6,.45)),('b0',(1e-6,.3)),('b',(1e-6,.1)),('d',(1e-3,.9)),('t',(.005,.995))): setattr(pr,k,mix(o[k],getattr(pr,k),eta,cl))
            pv.h=mix(h0,pv.h,eta,(1e-4,.98))
        pr.d[pv.nu:]=1.; fixF(pr); hist.append(e)
        if it%every==every-1 or it==its-1:
            j=np.argsort(-pr.b[pv.nu:])[:5]; log('%2d ev %.3f | gates: sum of rates %.5f | births real qubits %.4f | sum of fault rates %.4f | %s | %.0f s'%(it,np.mean(hist[-every:]),pr.b[pv.nu:].sum(),pr.b[:pv.nu].sum(),pr.p[:,0].sum(),' '.join('%s %.5f h%.2f'%(names[i],pr.b[pv.nu+i],pv.h[i]) for i in j),time.time()-t))
    return hist
def pack(pv,evs,rs): pr=pv.o; return dict(p=pr.p,b0=pr.b0,b=pr.b,d=pr.d,t=pr.t,h=pv.h,ci=list(pr.ci),ki=list(pr.ki),ev=evs,rs=rs)
if __name__=='__main__':
    S,b,out,rs,s1,n1,its,nb,eta,keep=sys.argv[1],sys.argv[2],sys.argv[3],[int(x) for x in sys.argv[4].split(',')],int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]),int(sys.argv[8]),float(sys.argv[9]),float(sys.argv[10]); log=lambda *a:print(*a,flush=True); t0=time.time()
    fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); co={q:tuple(int(v) for v in a) for q,a in circ(S,b,rs[0]).get_final_qubit_coordinates().items()}; nm=lambda g:'%s-%s/%d'%(''.join(map(str,co[g[0]])),''.join(map(str,co[g[1]])),g[2]); r1=[r for r in rs if r<=20] or rs[:1]
    pv,M,M0,old,E,evs=setup(S,b,r1,None,fit); log('visible gate sides',len(evs),'set up in %.0f s'%(time.time()-t0)); pr=pv.o; pr.b[pv.nu:]=pr.b0[pv.nu:]=1e-4; pv.h[:]=.8; fixF(pr); tr={r:data(S,P,b,r,0,20000) for r in rs}
    em(pv,M,{r:tr[r] for r in r1},s1,n1,eta,11,log,[nm(g) for g in evs]); rate=pr.b[pv.nu:].copy(); k=np.argsort(-rate); log('after screening:',' | '.join('%s %.6f h%.2f'%(nm(evs[i]),rate[i],pv.h[i]) for i in k[:25])); kept=[int(i) for i in k if rate[i]>keep]; log('kept',len(kept)); z=pack(pv,evs,r1); pickle.dump(z,open(out+'.screen','wb'))
    ev2=[evs[i] for i in kept]; pv2,M,M0,old,E,_=setup(S,b,rs,ev2,fit); p2=pv2.o; ic={k:i for i,k in enumerate(z['ci'])}; ik={k:i for i,k in enumerate(z['ki'])}; nu=pv2.nu
    for k_,i in p2.ci.items():
        if k_ in ic: p2.p[i]=z['p'][ic[k_]]
    for k_,i in p2.ki.items():
        if k_ in ik: p2.t[i]=z['t'][ik[k_]]
    p2.b0[:nu],p2.b[:nu],p2.d[:nu]=pr.b0[:nu],pr.b[:nu],pr.d[:nu]; p2.b0[nu:]=pr.b0[nu:][kept]; p2.b[nu:]=rate[kept]; p2.d[nu:]=1.; pv2.h=pv.h[kept].copy(); fixF(p2); del pv,M0,old
    em(pv2,M,tr,its,nb,eta,77,log,[nm(g) for g in ev2]); pickle.dump(pack(pv2,ev2,rs),open(out,'wb')); log('final:',' | '.join('%s %.6f h%.2f'%(nm(ev2[i]),p2.b[nu+i],pv2.h[i]) for i in np.argsort(-p2.b[nu:])),'%.0f s'%(time.time()-t0))
