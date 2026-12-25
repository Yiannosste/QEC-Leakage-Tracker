"""structure search from the syndrome: which simultaneous pairs of faults (any two qubits, same round) does the data ask for?
candidates start at a tiny rate, EM decides, survivors join the model"""
import sys; from s72 import *; from lt2 import kick_vectors
def faults(c,m):
    """distinct detector patterns of single-qubit Paulis, grouped by round"""
    X,tick,used,last=geometry(c); flat=list(c.flattened()); pos=np.empty(m.nd,int); pos[m.key]=np.arange(m.nd)
    ks=[(i,q,P,(i,q,P)) for i in tick for q in used for P in 'XZ']; V={g:v[0] for g,v in kick_vectors(flat,ks,c.num_qubits,m.nd,pos).items()}; out={}
    for i in tick:
        for q in used:
            x,z=V[(i,q,'X')],V[(i,q,'Z')]
            for v,P in ((x,'X'),(z,'Z'),(x^z,'Y')):
                if v&((1<<m.nd)-1): out.setdefault(tick[i],{}).setdefault(v,(q,P,i))
    return out
def candidates(c,m,maxdet=8,maxspan=2):
    F=faults(c,m); have={(tuple(D),o) for D,o,p in m.mech}; bit=1<<m.nd; out={}
    for r,f in F.items():
        L=list(f.items())
        for a in range(len(L)):
            for b in range(a+1,len(L)):
                (x,(q,P,i)),(y,(q2,P2,j))=L[a],L[b]
                if q==q2: continue
                v=x^y; w=v&(bit-1); n=bin(w).count('1')
                if not w or n>maxdet or v in out: continue
                out[v]=(q,P,i,q2,P2,j)
    r=[]
    for v,s in out.items():
        o=v>>m.nd&1; w=v&(bit-1); D=[]
        while w: l=(w&-w).bit_length()-1; D.append(l); w&=w-1
        if (tuple(D),o) in have: continue
        z=m.xyz[D][:,2]
        if z.max()-z.min()>=maxspan: continue
        r.append((D,o,s))
    return r
def key(m,D,o): 
    Y=m.xyz; l0=min(int(Y[x,2]) for x in D); return ('x',o,tuple(sorted((float(Y[x,0]),float(Y[x,1]),int(Y[x,2])-l0) for x in D)))
def extend5(m,cand,p0=2e-5):
    """m: LT5 model of s72, cand: list of (detectors, observable) with classes from key()"""
    mech=[(list(D),o,p) for D,o,p in m.mech]+[(list(D),o,p0) for D,o in cand]; b=LT5(m.nd,mech,m.grp,m.nq,m.R,m.lay,np.full(m.nq,1e-3),np.full(m.nq,20.)); b.key=m.key; b=b.prep()
    for k in ('ids','dm','xyz','last','order','nmeas'): setattr(b,k,getattr(m,k))
    old={(tuple(D),o):i for i,(D,o,p) in enumerate(m.mech)}; ix=[old.get((tuple(D),o),-1) for D,o,p in b.mech]; b.ck=[m.ck[i] if i>=0 else key(m,D,o) for i,(D,o,p) in zip(ix,b.mech)]; ms=[int(m.ms[i]) if i>=0 else -1 for i in ix]
    km={}; pq0,pr0,pp0=m.ip[9],m.ip[10],m.ip[8]; pq,pr,pp=b.ip[9],b.ip[10],b.ip[8]
    for i in range(m.nd):
        for p in range(pp0[i],pp0[i+1]): km[(int(pq0[p]),int(pr0[p]),i)]=p
    b.kk=[None]*b.np; ps=np.full(max(b.np,1),-1)
    for i in range(b.nd):
        for p in range(pp[i],pp[i+1]): o=km[(int(pq[p]),int(pr[p]),i)]; b.kk[p]=m.kk[o]; ps[p]=m.ps[o]
    b.prep5(ms,ps); return b
def merge(pr,old):
    for k,i in old.ci.items():
        if k in pr.ci: pr.p[pr.ci[k]]=old.p[i]   # a model of a few round counts may lack some edge classes
    pr.b0,pr.b,pr.d=old.b0.copy(),old.b.copy(),old.d.copy()
    for k,i in old.ki.items():
        if k in pr.ki: pr.t[pr.ki[k]]=old.t[i]
    return pr
def pack(S,patch,b,r,classes):
    """the model of round count r with the mechanisms of the given classes added"""
    m=model5(S,patch,b,r); c=stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); C=[(D,o) for D,o,s in candidates(c,m) if key(m,D,o) in classes]; return extend5(m,C)
if __name__=='__main__':
    S,patch,b,mode,init=sys.argv[1:6]; o=dict(x.split('=') for x in sys.argv[6:]); g=lambda k,d:type(d)(eval(o[k])) if k in o else d
    rs=eval(o.get('rs','[10,20]')); leak=mode=='leak'; M0={r:model5(S,patch,b,r) for r in RSG}; old=P5(M0,True).load(init); ME={}; src={}
    for r in rs:
        t=time.time(); c=stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); C=candidates(c,M0[r]); [src.setdefault(key(M0[r],D,o_),s) for D,o_,s in C]; ME[r]=extend5(M0[r],[(D,o_) for D,o_,s in C]); print(r,'base',len(M0[r].mech),'candidates',len(C),'classes',len({k for k in ME[r].ck if k[0]=='x'}),'width',M0[r].width,ME[r].width,round(ME[r].mean_width,1),'%.0fs'%(time.time()-t),flush=True)
    pr=merge(P5(ME,True),old); rng=np.random.default_rng(0); tr={r:data(S,patch,b,r,0,20000) for r in rs}; isx=np.array([k[0]=='x' for k in pr.ci]); names=list(pr.ci); 
    for it in range(g('nit',12)):
        t=time.time(); A,ev,dead,nll,_=estep5(pr,ME,tr,rng,g('nb',500),leak,dict(K=1000,dcut=1e-3,delta=1e-5))
        if it==0: s=A['p'].sum(1)/np.maximum(A['n'].sum(1),1)/pr.p[:,0]; print('score ratio of candidates, quantiles',np.round(np.quantile(s[isx],[.05,.5,.9,.95,.99,1]),2),flush=True)
        # acceleration of the multiplicative update for the candidates: square the growth factor
        q0=pr.p[:,0].copy(); mstep5(pr,A,(it+1)**-.6 if it else 1.,leak); q=(pr.S['p'].sum(1)*pr.W+2e-5)/(pr.S['n'].sum(1)*pr.W+1)
        pr.p[isx]=np.clip(q[isx],1e-8,.4)[:,None]
        print(it,'ev %.3f'%ev,'dead',dead,'%.0fs'%(time.time()-t),'extra: sum %.4f, over 1e-4: %d, over 3e-4: %d'%(pr.p[isx,0].sum(),(pr.p[isx,0]>1e-4).sum(),(pr.p[isx,0]>3e-4).sum()),'base sum %.4f'%pr.p[~isx].mean(1).sum(),flush=True)
    w=[(float(pr.p[i,0]),names[i],src.get(names[i])) for i in np.nonzero(isx)[0]]; w.sort(key=lambda x:-x[0]); 
    for x in w[:45]: print('%.5f'%x[0],x[1][1],x[1][2],x[2])
    pickle.dump(w,open(o.get('save','gcache/pairs.pkl'),'wb'))
