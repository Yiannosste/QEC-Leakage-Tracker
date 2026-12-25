"""go on learning from a saved model with leaking faults, optionally with more events, and with over-relaxed EM (each parameter moves eta times as far as EM asks, in log odds).
vq3.py sample basis in.pkl out.pkl its shots rounds eta [coin prefix zmin]"""
from vq2 import *
S,b,fin,out,its,nb,rs,eta=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6]),[int(x) for x in sys.argv[7].split(',')],float(sys.argv[8]); p='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{p}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(fin,'rb')); evs=list(z['ev']); new={}
if len(sys.argv)>9:
    pre,zmin=sys.argv[9],float(sys.argv[10]); g=lambda k:[pickle.load(open(x,'rb')) for x in sorted(glob.glob(f'innov/{pre}_{k}_*.pkl'))]; A,B=g('real'),g('sim'); n1,n2=sum(x['n'] for x in A),sum(x['n'] for x in B); J1,J2=sum(x['Jb'].astype(float) for x in A),sum(x['Jb'].astype(float) for x in B)*n1/n2; inv={i:k for i,k in enumerate(z['ci'])}
    for q,d,k in zip(*np.nonzero((J1-J2)/np.sqrt(J1+J2*n1/n2+1)>zmin)):
        if d-3 in(-2,-1,0):
            e=(int(q),(inv[k][1],inv[k][2]))
            if e not in evs: new[e]=new.get(e,0)+(J1[q,d,k]-J2[q,d,k])/n1/22
    print('new events',[(q,k[1],round(v,6)) for (q,k),v in new.items()],flush=True)
nu0=len(z['b'])-len(evs); evs2=evs+list(new); old,M0=restore(S,p,b,fit,rs); M={r:addfault(M0[r],evs2) for r in rs}; pv=PV(M,old,evs2); pr=pv.o; ic={k:i for i,k in enumerate(z['ci'])}; ik={k:i for i,k in enumerate(z['ki'])}
for k,i in pr.ci.items():
    if k in ic: pr.p[i]=z['p'][ic[k]]
for k,i in pr.ki.items(): pr.t[i]=z['t'][ik[k]] if k in ik else .98
n=len(z['b']); pr.b0[:n],pr.b[:n],pr.d[:n]=z['b0'],z['b'],z['d']; pr.b[n:]=pr.b0[n:]=list(new.values()); pr.d[nu0:]=1.; pv.h[:len(evs)]=z['h']; pv.h[len(evs):]=.7
lo=lambda x:np.log(x/(1-x)); si=lambda x:1/(1+np.exp(-x)); mix=lambda a,b_,cl:np.clip(si(lo(np.clip(a,1e-9,1-1e-9))+eta*(lo(np.clip(b_,1e-9,1-1e-9))-lo(np.clip(a,1e-9,1-1e-9)))),*cl)
tr={r:data(S,p,b,r,0,20000) for r in rs}; rng=np.random.default_rng(77); kw=dict(K=1000,dcut=3e-4,delta=3e-5); t=time.time(); hist=[]
for it in range(its):
    o={k:getattr(pr,k).copy() for k in ('p','b0','b','d','t')}; h0=pv.h.copy(); A,e=estep(pv,M,tr,rng,nb,kw); g=1. if it==0 else max((it+1)**-.6,.2 if it<its*.6 else 0); mstep(pv,A,g)
    if eta!=1:
        for k,cl in (('p',(1e-6,.45)),('b0',(1e-6,.3)),('b',(1e-6,.1)),('d',(1e-3,.9)),('t',(.005,.995))): setattr(pr,k,mix(o[k],getattr(pr,k),cl))
        pv.h=mix(h0,pv.h,(1e-4,.98))
    pr.d[pv.nu:]=1.
    for k,i in pr.ki.items():
        if k[0]>=pv.nu: pr.t[i]=.98
    hist.append(e)
    if it%5==4: print('%2d ev %.3f | events: sum of rates %.5f goes on %.2f | births real qubits %.4f | sum of fault rates %.4f | %.0f s'%(it,np.mean(hist[-5:]),pr.b[pv.nu:].sum(),(pr.b[pv.nu:]*pv.h).sum()/max(pr.b[pv.nu:].sum(),1e-12),pr.b[:pv.nu].sum(),pr.p[:,0].sum(),time.time()-t),flush=True)
    if it%10==9 or it==its-1: pickle.dump(dict(p=pr.p,b0=pr.b0,b=pr.b,d=pr.d,t=pr.t,h=pv.h,ci=list(pr.ci),ki=list(pr.ki),ev=evs2,rs=rs),open(out,'wb'))
