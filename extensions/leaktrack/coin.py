"""All coincidences, for a model with leaking faults: leak starts x faults, leak ends x faults, leak starts x leak starts, faults x faults, up to 3 rounds apart. Posterior chances of the backward pass, real shots against shots drawn from the model.
coin.py sample basis model.pkl|base rounds first last out.pkl [sim]"""
from vq2 import *; from fsamp2 import fsample2
S,b,f,r,a0,a1,out=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; sim=len(sys.argv)>8; p='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{p}_{b}_leak_ev.pkl','rb'))
z=pickle.load(open(f,'rb')) if f!='base' else None
if z is None: old,M0=restore(S,p,b,fit,[r]); z=dict(ev=[],ci=[],ki=[],p=old.p,t=old.t,b0=old.b0,b=old.b,d=old.d,h=np.zeros(0))
pv,M=restore2(S,b,[r],z,fit); m0=M[r]; m=as6(m0); a=pv.args(m0,r); pr=pv.o; nu=pv.nu
D=fsample2(m0,a,a1-a0,np.random.default_rng(a0+11))[0] if sim else data(S,p,b,r,a0,a1)[0]
t=time.time(); tz=np.round(m0.xyz[:,2]-m0.xyz[:,2].min()).astype(int); mr=np.array([tz[list(x[0])].min() for x in m0.mech]); cls=pr.ix[r]; nc=len(pr.p); nq=m0.nq
Jb=np.zeros((nu,7,nc),np.float32); Jd=np.zeros((nu,7,nc),np.float32); BB=np.zeros((nq,7,nq)); B=np.zeros((nq,m0.R)); E0=np.zeros(nc); K=[]; V=[]; F={}
def flush():
    global K,V
    if not K: return
    k=np.concatenate(K); v=np.concatenate(V); u,i=np.unique(k,return_inverse=True); w=np.bincount(i,v)
    for x,y in zip(u.tolist(),w.tolist()): F[x]=F.get(x,0.)+y
    K,V=[],[]
for s in range(len(D)):
    c=m.run(D[s:s+1],K=1000,dcut=1e-3,delta=1e-4,flo=1e-3,learn=True,**a)[2]; pm=c['err'].sum(1); bi=c['birth']; bk=c['back']; B+=bi; j=np.nonzero(pm>.01)[0]; np.add.at(E0,cls[j],pm[j])
    for A,X in ((Jb,bi[:nu]),(Jd,bk[:nu])):
        qs,rs=np.nonzero(X>.03)
        for q,rr in zip(qs,rs):
            if rr<4 or rr>r-4: continue
            d=mr[j]-rr; k=np.abs(d)<=3; np.add.at(A[q],(d[k]+3,cls[j[k]]),pm[j[k]]*X[q,rr])
    qs,rs=np.nonzero(bi>.03)
    for x in range(len(qs)):
        if 4<=rs[x]<=r-4:
            d=rs-rs[x]; k=(np.abs(d)<=3)&(np.arange(len(qs))!=x); np.add.at(BB[qs[x]],(d[k]+3,qs[k]),bi[qs[k],rs[k]]*bi[qs[x],rs[x]])
    j=j[(mr[j]>=3)&(mr[j]<=r-4)&(pm[j]>.05)]; o=np.argsort(mr[j],kind='stable'); j=j[o]; dm=mr[j][None]-mr[j][:,None]; x,y=np.nonzero((dm>=0)&(dm<=3)&~((dm==0)&(np.arange(len(j))[:,None]>=np.arange(len(j))[None])))
    c1,c2,d=cls[j[x]],cls[j[y]],dm[x,y]; sw=(d==0)&(c1>c2); c1,c2=np.where(sw,c2,c1),np.where(sw,c1,c2); K.append((c1.astype(np.int64)*nc+c2)*4+d); V.append((pm[j[x]]*pm[j[y]]).astype(np.float32))
    if s%1000==999: flush()
flush(); F={k:v for k,v in F.items() if v>1}
pickle.dump(dict(Jb=Jb,Jd=Jd,BB=BB,B=B,E=E0,F=F,n=len(D),nc=nc),open(out,'wb')); print('model' if sim else 'real',len(D),'%.0f s'%(time.time()-t),flush=True)
