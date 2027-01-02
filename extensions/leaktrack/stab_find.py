"""the search for missing error classes (same idea as cooc2.py and pairx.py): draw error histories from the decoder's own sum, count which two errors come together more often than chance, join them. No labels.
stab_find.py group in.pkl out.pkl [T=20,50 n=4000 ns=4 z=3 lag=2 thr=2]"""
from stab import *; from psample import histories; from multiprocessing import Pool
g_,start,out=sys.argv[1:4]; o=dict(x.split('=') for x in sys.argv[4:]); g=lambda k,d:type(d)(o[k]) if k in o else d; Ts=[int(x) for x in o.get('T','20,50' if g_=='base' else '20,100').split(',')]; ns=g('ns',4); LAG=g('lag',2); t0=time.time(); setg(g_)
z=pickle.load(open(start,'rb')); cl=classes(P); ex=dict(z.get('extra',{})); leak=g('leak',1)>0
def one(a):
    T,lo,hi=a; m=M[T]; X=shots(P,T,'train')[0]; ix=np.random.default_rng(5).permutation(len(X))[lo:hi]; ar=pr.args(m)
    if not leak: ar['pB']=ar['pB']*0
    ids,l,e=histories(m,X[ix],ar,ns,0,None,K=1000,dcut=1e-3,delta=1e-4,mf=900 if T>30 else 300); n=len(ix); C=np.zeros((nc,nc,LAG+1)); F=np.zeros(nc); c0,t=info[T]; nm=len(m.mech)
    for i in range(n):
        for k in range(ns):
            r=ids[i,k]; r=r[(r>=0)&(r<nm)]; r=r[c0[r]>=0]; a=c0[r]; b=t[r]; np.add.at(F,a,1); d=b[None,:]-b[:,None]; x,y=np.nonzero((d>=0)&(d<=LAG)); keep=(x!=y)&((d[x,y]>0)|(a[x]<a[y])|((a[x]==a[y])&(x<y))); np.add.at(C,(a[x[keep]],a[y[keep]],d[x[keep],y[keep]]),1)
    return C/ns,F/ns,n
if __name__=='__main__':
    M={T:model(P,T,cl,ex,z['q']) for T in Ts}; pr=par(M,z); info={}; names={}
    for T,m in M.items():
        c0=np.full(len(m.mech),-1); t=np.zeros(len(m.mech),int)
        for i,(k,(D,_,_p)) in enumerate(zip(m.ck,m.mech)):
            sh,ob=k[1:3] if k[0] not in('xs','xe') else (None,None)
            tt=min(int(m.lab[x,1]) for x in D); t[i]=tt
            if 2<=tt<=T-4 and sh: c0[i]=names.setdefault((sh,ob),len(names))
        info[T]=(c0,t)
    nc=len(names); nm=list(names); C=np.zeros((nc,nc,LAG+1)); E=np.zeros_like(C); F=np.zeros(nc); R=0; pf=np.zeros(nc); N=g('n',4000); jobs=[(T,i,i+200) for T in Ts for i in range(0,N,200)]
    with Pool(g('thr',4)) as p:
        for (T,_,_),(c,f,n) in zip(jobs,p.imap(one,jobs)):
            C+=c; F+=f; m=M[T]; c0,t=info[T]; mp=pr.p[pr.ix[T]]; pf+=n*np.bincount(c0[c0>=0],weights=mp[c0>=0],minlength=nc); tt=np.arange(2,T-3); r=np.zeros((nc,T+1)); np.add.at(r,(c0[c0>=0],t[c0>=0]),mp[c0>=0])
            for d in range(LAG+1): e=r[:,:T+1-d]@r[:,d:].T; E[:,:,d]+=n*(e if d else np.triu(e,1)+np.diag(np.diag(e))*0)
            R+=n*(T-5)
    print('bulk classes',nc,'errors drawn / expected %.3f'%(F.sum()/pf.sum()),'close pairs drawn / expected',np.round(C.sum((0,1))/E.sum((0,1)),3),'%.0f s'%(time.time()-t0),flush=True)
    acc={}
    for a,b,d in zip(*np.nonzero((C>0)|(E>0))):
        s=set(nm[a][0])^{(c,t+int(d)) for c,t in nm[b][0]}
        if not s or (a==b and d==0): continue
        l=min(t for _,t in s); sh=tuple(sorted((c,t-l) for c,t in s)); ob=nm[a][1]^nm[b][1]; v=acc.setdefault(sh,[0,0,0,0]); v[ob]+=C[a,b,d]; v[2+ob]+=E[a,b,d]
    new={}
    for sh,(c0,c1,e0,e1) in acc.items():
        c,e=c0+c1,e0+e1; zz=(c-e)/np.sqrt(e+1)
        if zz<g('z',3.) or len(sh)>12: continue
        ob=int(c1-e1>c0-e0)
        if (sh,ob) in names or (sh,ob) in ex: continue
        new[sh,ob]=(c-e)/R
    top=sorted(new.items(),key=lambda x:-x[1]); print('new classes',len(new),'sum of rates %.4f per round, old %.4f'%(sum(new.values()),pf.sum()/R)); [print('  %.5f'%r,k) for k,r in top[:25]]
    if g('max',0): new=dict(top[:g('max',0)])
    ex.update({k:max(r,1e-6) for k,r in new.items()}); pickle.dump(dict(z,extra=ex),open(out,'wb'))
