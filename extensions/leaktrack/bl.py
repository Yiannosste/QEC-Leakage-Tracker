"""Label-free learning on ibm_boston: stepwise EM over the pruned sum. Parameters are tied over time and shared by all round counts of a patch and basis.
Shots 0..2047 of every setting = calibration, shots 2048..4095 = test (never touched here)."""
import sys,os,json,pickle,time,numpy as np
from boston import load,geometry,ROOT
from lt3 import LT3
SET='2026-06-01_memory_patches_d3_d5'; NCAL=2048; EDGE=4
os.makedirs('bcache',exist_ok=True)
def gates(vs):
    # kick space of one leaked qubit in one round, written as single-gate kicks (difference of two successive ticks), lightest first
    out=[]
    for a in (0,1):
        w=vs[a::2]; out+=[w[i]^w[i+1] for i in range(len(w)-1)]+[w[-1]]
    return sorted((v for v in out+list(vs) if v),key=lambda v:bin(v).count('1'))
BAS=os.environ.get('KBASIS','')
def ext(grp,mp_,c):
    # wider footprint: the leaked qubit first (as before), then kicks on the qubits it shares a gate with
    nb={}
    for i in c.flattened():
        if i.name in ('CX','CZ'):
            t=[x.value for x in i.targets_copy()]
            for x,y in zip(t[::2],t[1::2]): nb.setdefault(x,set()).add(y); nb.setdefault(y,set()).add(x)
    return {(mp_[q],r):list(v)+sorted((w for p in sorted(nb.get(q,())) for w in grp.get((p,r),[]) if w),key=lambda w:bin(w).count('1')) for (q,r),v in grp.items() if q in mp_}
def leads(vs):
    b={}
    for v in vs:
        while v:
            l=(v&-v).bit_length()-1
            if l in b: v^=b[l]
            else: b[l]=v; break
    return set(b)
def model(patch,basis,r,dup=1):
    f=f'bcache/{patch}_{basis}{BAS}_r{r:02d}'+(f'_x{dup}' if dup>1 else '')+'.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    c,_,_,m=load(f'{ROOT}/{SET}/{patch}/state_{dict(Z="0",X="plus")[basis]}/r{r:02d}'); X,tick,used,last=geometry(c); lk=np.zeros(c.num_qubits,bool); lk[used]=True; best=None
    for o in ('x','y'):
        d=LT3.from_circuit(c,pL=1e-3,tau=20.,order=o,pos_xyz=X[:,:3],tick_rounds=tick,leakable=lk)
        if dup>1: # several independent leak processes per qubit, same kick space
            nq=d.nq; key=d.key; d=LT3(d.nd,d.mech,{(q+a*nq,r_):v for a in range(dup) for (q,r_),v in d.grp.items()},dup*nq,d.R,d.lay,np.tile(d.pL,dup),np.tile(d.tau,dup)); d.key=key
        if best is None or d.mean_width<best.mean_width: best=d
    b=best; key=b.key; ids=np.array(used); mp_={q:i for i,q in enumerate(used)}; nu=len(used) # keep only the qubits of the patch
    base={(mp_[q],r_):leads(v) for (q,r_),v in b.grp.items() if q in mp_}
    if dup==1: b=LT3(b.nd,b.mech,{(mp_[q],r_):(gates(v) if BAS else v) for (q,r_),v in b.grp.items() if q in mp_} if BAS!='n' else ext(b.grp,mp_,c),nu,b.R,b.lay,np.full(nu,1e-3),np.full(nu,20.)); b.key=key
    G=set()
    for i in c.flattened():
        if i.name in ('CX','CZ'): t=[mp_[x.value] for x in i.targets_copy()]; G|={(x,y) for x,y in zip(t[::2],t[1::2])}|{(y,x) for x,y in zip(t[::2],t[1::2])}
    dm=np.full((nu,nu),99); 
    for q in range(nu):
        fr=[q]; k=0; seen={q}
        while fr:
            for z in fr: dm[q,z]=k
            fr=[y for x in fr for (z,y) in G if z==x and y not in seen]; fr=list(dict.fromkeys(fr)); seen|=set(fr); k+=1
    b=b.prep(); b.ids=ids; b.dm=dm; Y=X[b.key]; b.xyz=Y; last=int(Y[:,2].max())
    def when(l): return ('s',int(l)) if l<EDGE else (('e',int(last-l)) if last-l<EDGE else ('b',int(l)%2))
    b.ck=[]
    for D,o,p in b.mech: l0=min(int(Y[x,2]) for x in D); b.ck.append((when(l0),o,tuple(sorted((float(Y[x,0]),float(Y[x,1]),int(Y[x,2])-l0) for x in D))))
    pq,pr=b.ip[9],b.ip[10]; pp=b.ip[8]; b.kk=[None]*b.np
    for i in range(b.nd):
        for p in range(pp[i],pp[i+1]): b.kk[p]=(int(pq[p]),when(pr[p]) if when(pr[p])[0]!='b' else ('b',int(pr[p])%2),float(Y[i,0]),float(Y[i,1]),int(Y[i,2])-int(pr[p]),i in base[(int(pq[p]),int(pr[p]))])
    b.last=last; pickle.dump(b,open(f,'wb')); return b
def shots(patch,s,r):
    p=f'{ROOT}/{SET}/{patch}/state_{s}/r{r:02d}'; m=json.load(open(p+'/metadata.json')); n=m['shots']
    D=np.unpackbits(np.fromfile(p+'/detection_events.b8',np.uint8).reshape(n,-1),axis=1,bitorder='little')[:,:m['num_detectors']]; O=np.unpackbits(np.fromfile(p+'/obs_flips_actual.b8',np.uint8).reshape(n,-1),axis=1,bitorder='little')[:,0].astype(bool); return D,O,m
class Params:
    """tied parameters: error classes, birth (first layer / later) and return rate per qubit, kick channel classes"""
    def __init__(s,models):
        s.ci={}; s.ki={}; p0=[]; 
        for b in models.values():
            for k,m in zip(b.ck,b.mech):
                if k not in s.ci: s.ci[k]=len(p0); p0.append(m[2])
            for k in b.kk: s.ki.setdefault(k,len(s.ki))
        s.ix={r:np.array([s.ci[k] for k in b.ck]) for r,b in models.items()}; s.kx={r:np.array([s.ki[k] for k in b.kk],int) for r,b in models.items()}
        nq=next(iter(models.values())).nq; s.p0=np.array(p0); s.p=s.p0.copy(); s.b0=np.full(nq,2e-3); s.b=np.full(nq,1e-3); s.d=np.full(nq,.05); s.t=np.array([[.5,.5] if (len(k)<6 or k[5]) else [.05,.95] for k in s.ki]); s.t0=s.t.copy(); s.h=np.array([.01,.01,.005,.001]); s.hop=True; s.dc=np.minimum(next(iter(models.values())).dm,4)-1
        s.S=None; s.n=0
    def args(s,b,r): 
        pB=np.repeat(s.b[:,None],b.R,1); pB[:,0]=s.b0; pB=np.where(b.pB>0,pB,0); pD=np.repeat(s.d[:,None],b.R,1); u=s.t[s.kx[r]]; T=np.stack([1-u,u],2); return dict(mp=s.p[s.ix[r]],pB=pB,pD=pD,T=T,H=np.where(s.dc>=0,s.h[s.dc],0) if s.hop else None)
    def save(s,f): np.savez(f,p=s.p,b0=s.b0,b=s.b,d=s.d,t=s.t,p0=s.p0,h=s.h*s.hop)
    def load(s,f): z=np.load(f); [setattr(s,k,z[k]) for k in ('p','b0','b','d','t','h')]; s.hop=s.h.max()>0; return s
def estep(pr,models,data,rng,nb,leak,kw,threads):
    """data = {(state, r): detection events}; nb shots per setting"""
    nq=len(pr.b); A=[np.zeros((len(pr.p),2)),np.zeros((nq,2)),np.zeros((nq,2)),np.zeros((nq,2)),np.zeros((len(pr.t),2,2)),np.zeros((4,2))]; ev=0; tot=0; dead=0
    for (st,r),D in data.items():
        b=models[r]; ix=rng.choice(len(D),min(nb,len(D)),replace=False); l,e,c,oc=b.run(D[ix],learn=True,blind=not leak,occ=True,threads=threads,**kw,**pr.args(b,r)); n=c['n']; dead+=len(ix)-n; ok=e>-1e299; ev+=e[ok].sum(); tot+=n
        np.add.at(A[0][:,0],pr.ix[r],c['err']); np.add.at(A[0][:,1],pr.ix[r],n)
        if leak:
            o=oc[ok].sum(0).astype(float); act=b.pB>0; A[1][:,0]+=c['birth'][:,0]*act[:,0]; A[1][:,1]+=n*act[:,0]
            A[2][:,0]+=(c['birth']*act)[:,1:].sum(1); A[2][:,1]+=((n-o[:,:-1])*act[:,1:]).sum(1); A[3][:,0]+=c['back'][:,1:].sum(1); A[3][:,1]+=(c['back']+c['stay'])[:,1:].sum(1); np.add.at(A[4],pr.kx[r],c['kick'][:b.np]); [A[5].__setitem__(k,A[5][k]+c['hop'][pr.dc==k].sum(0)) for k in range(4)]
    return A,ev/tot,dead
def mstep(pr,A,g,leak,scale):
    """stepwise EM: running sufficient statistics (per unit exposure), prior pseudo-counts keep rare classes near the starting value"""
    A=[x/scale for x in A]; pr.S=A if pr.S is None else [(1-g)*s+g*x for s,x in zip(pr.S,A)]; S=pr.S; f=pr.W
    pr.p=np.clip((S[0][:,0]*f+5*np.maximum(pr.p0,1e-4))/(S[0][:,1]*f+5),1e-6,.45)
    if leak: pr.b0=np.clip((S[1][:,0]*f+1)/(S[1][:,1]*f+500),1e-6,.3); pr.b=np.clip((S[2][:,0]*f+1)/(S[2][:,1]*f+1000),1e-6,.1); pr.d=np.clip((S[3][:,0]*f+2)/(S[3][:,1]*f+40),1e-3,.9); pr.t=np.clip((S[4][:,:,1]*f+20*pr.t0)/(S[4].sum(2)*f+20),.005,.995); pr.h=np.clip((S[5][:,0]*f+.5)/(S[5][:,1]*f+500),0,.5)
