"""Build the joint (Pauli error, leakage) model of a Stim memory circuit and decode with mht.cpp."""
import ctypes, os, sys, subprocess, numpy as np, stim
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
H = os.path.dirname(os.path.abspath(__file__))
def lib():
    so, src = f'{H}/mht.so', f'{H}/mht.cpp'
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(['g++','-O3','-march=native','-fopenmp','-shared','-fPIC','-o',so,src])
    return ctypes.CDLL(so)
def dem_mechs(dem):
    acc = {}
    for ins in dem.flattened():
        if ins.type != 'error': continue
        p = ins.args_copy()[0]; D=set(); o=0
        for t in ins.targets_copy():
            if t.is_relative_detector_id(): D ^= {t.val}
            elif t.is_logical_observable_id(): o ^= 1
        k=(tuple(sorted(D)),o); q=acc.get(k,0.); acc[k]=q*(1-p)+p*(1-q)
    return acc
class Base:
    pass
class Decoder:
    def __init__(s, sampler, pL, tau, order='x', dem=None):
        c = s.c = sampler.circuit; nd = s.nd = c.num_detectors; nq = s.nq = sampler.nq; R = s.R = sampler.rounds
        co = c.get_detector_coordinates(); X = np.array([co[i] for i in range(nd)])
        key = np.lexsort((X[:,1], X[:,0], X[:,2])) if order=='x' else np.lexsort((X[:,0], X[:,1], X[:,2]))
        s.key = key; pos = np.empty(nd,int); pos[key]=np.arange(nd); lay = X[key,2].astype(int)
        s.pL = np.where(sampler.leakable, pL, 0.0); s.tau = tau
        mech = [(sorted(pos[list(D)]),o,p) for (D,o),p in dem_mechs(dem if dem is not None else c.detector_error_model()).items() if D and p>0]
        mech.sort(key=lambda m:m[0][0])
        # kick symptoms
        flat = sampler.flat; ends=set(sampler.round_end); kicks=[]; r=0
        for i,ins in enumerate(flat):
            if ins.name=='TICK' and i>=sampler.started_at and r<R: kicks += [(i,q,P,r) for q in range(nq) if sampler.leakable[q] for P in 'XZ']
            if i in ends: r+=1
        n=len(kicks); by={}
        for a,(i,q,P,r) in enumerate(kicks): by.setdefault((i,P),[]).append((a,q))
        sim=stim.FlipSimulator(batch_size=-(-n//64)*64,num_qubits=nq,disable_stabilizer_randomization=True)
        for i,ins in enumerate(flat):
            for P in 'XZ':
                if (i,P) in by:
                    m=np.zeros((nq,-(-n//64)*64),bool)
                    for a,q in by[i,P]: m[q,a]=True
                    sim.broadcast_pauli_errors(pauli=P,mask=m,p=1.0)
            if ins.name in ('X_ERROR','Z_ERROR','DEPOLARIZE1','DEPOLARIZE2','Y_ERROR','PAULI_CHANNEL_1','PAULI_CHANNEL_2'): continue
            if ins.name in ('M','MR','MX','MZ','MRX'): ins=stim.CircuitInstruction(ins.name,ins.targets_copy(),[])
            sim.do(ins)
        DF=sim.get_detector_flips(); OF=sim.get_observable_flips()
        grp={}
        for a,(i,q,P,r) in enumerate(kicks):
            v=0
            for dd in np.nonzero(DF[:,a])[0]: v|=1<<int(pos[dd])
            if OF[0,a]: v|=1<<nd
            grp.setdefault((q,r),[]).append(v)
        piv=[[] for _ in range(nd)]; birth=[[] for _ in range(nd)]
        for (q,r),vs in grp.items():
            basis={}
            for v in vs:
                while v:
                    l=(v&-v).bit_length()-1
                    if l in basis: v^=basis[l]
                    else: basis[l]=v; break
            assert nd not in basis, 'free logical kick'
            if not basis: continue
            for l,v in basis.items(): piv[l].append((q,r,v))
            birth[min(min(basis),int(np.nonzero(lay==r)[0][-1]))].append((q,r))
        s.grp=grp; s.lay=lay
        s._finish(mech,piv,birth,lay,grp)
    def _finish(s,mech,piv,birth,lay,grp):
        nd,nq,R=s.nd,s.nq,s.R
        # flags: leak decided for round r at first step; round r is "cur" while steps are in layer<=r, "prev" after layer r ends
        fl=[]
        for i in range(nd):
            for q,r,v in piv[i]:
                assert lay[i] in (r,r+1),(lay[i],r); fl.append(1 if lay[i]==r else 0)
            for q,r in birth[i]: assert lay[i]==r,(lay[i],r)
        le=np.full(nd,-1); 
        for i in range(nd):
            if i==nd-1 or lay[i+1]!=lay[i]: le[i]=lay[i]
        cp=lambda L:np.concatenate([[0],np.cumsum([len(x) for x in L])]).astype(np.int32)
        A=lambda x:np.array(x,dtype=np.int32)
        s.mech=mech; mpt=np.zeros(nd+1,int)
        for m in mech: mpt[m[0][0]+1]+=1
        touch=[[] for _ in range(nd)]
        for a,m in enumerate(mech):
            for d in m[0]: touch[d].append(a)
        flat_p=[(q*R+r,[d for d in range(nd) if v>>d&1],v>>nd&1) for i in range(nd) for q,r,v in piv[i]]
        # slots
        last=np.arange(nd); first=np.arange(nd)
        for m in mech: 
            for d in m[0]: first[d]=min(first[d],m[0][0])
        for i in range(nd):
            for q,r,v in piv[i]:
                for d in range(i,nd):
                    if v>>d&1: first[d]=min(first[d],i)
        slot=np.zeros(nd,int); free=list(range(127)); s.width=0; rel=[]
        openers=[[] for _ in range(nd)]
        for d in range(nd): openers[first[d]].append(d)
        used=0
        for i in range(nd):
            for d in openers[i]: slot[d]=free.pop(0); used+=1
            s.width=max(s.width,used); free.insert(0,slot[i]); free.sort(); used-=1
        s.a=dict(slot=A(slot),mptr=A(np.cumsum(mpt)),dptr=cp([m[0] for m in mech]),dlist=A([d for m in mech for d in m[0]]),mobs=A([m[1] for m in mech]),
          mp=np.array([m[2] for m in mech]),bptr=cp(birth),blist=A([q*R+r for b in birth for q,r in b] or [0]),pptr=cp(piv),pq=A([x[0] for x in flat_p]),
          vptr=cp([x[1] for x in flat_p]),vlist=A([d for x in flat_p for d in x[1]]),vobs=A([x[2] for x in flat_p]+fl),layer_end=A(le),tptr=cp(touch),tlist=A([m for t in touch for m in t]))
        s.L=lib(); s.rho=None
        # detectors a leaked (q,r) randomises
        s.nb=np.zeros((nq,R,nd),np.float32)
        for (q,r),vs in grp.items():
            for v in vs:
                for x in range(nd):
                    if v>>x&1: s.nb[q,r,x]=1
    def leak_guide(s,syn,alpha,pL,tau,lag=None):
        # per qubit two-state backward recursion; ratio of P(future rounds | leaked) to P(future | not leaked), tempered
        if s.rho is None:
            q=np.zeros(s.nd)
            for D,o,p in s.mech:
                for d in D: q[d]=q[d]*(1-p)+p*(1-q[d])
            s.rho=np.clip(q,.01,.4)
        llr=np.where(syn>0,np.log(.5/s.rho),np.log(.5/(1-s.rho))).astype(np.float32)
        em=np.einsum('qrx,nx->nqr',s.nb/2,llr,optimize=True)   # /2: each detector is touched in two rounds
        n,Q,R=em.shape; out=np.ones((n,Q,R),np.float32)
        for r in range(R-1,-1,-1):
            hi=R-1 if lag is None else min(R-1,r+lag); L=np.ones((n,Q))
            if lag is None:
                if r<R-1: L=(1-1/tau)*np.exp(em[:,:,r+1])*prev+1/tau
                prev=L; 
            else:
                for k in range(hi,r,-1): L=(1-1/tau)*np.exp(em[:,:,k])*L+1/tau
            out[:,:,r]=np.clip(L,1e-3,1e6)**alpha
        return np.ascontiguousarray(out.astype(np.float32))
    def decode(s,dets,K=1000,delta=1e-7,maxleak=8,la=3,alpha=0.,lag=None,threads=4,pL=None,tau=None):
        syn=np.ascontiguousarray(dets[:,s.key].astype(np.uint8)); n=len(syn); llr=np.zeros(n); ev=np.zeros(n)
        P=lambda x:x.ctypes.data_as(ctypes.c_void_p); a=s.a; pl=s.pL if pL is None else np.where(s.pL>0,pL,0.) if np.isscalar(pL) else pL
        pl=np.ascontiguousarray(pl,dtype=float); D=ctypes.c_double; G=s.leak_guide(syn,alpha,pl,s.tau if tau is None else tau,lag) if alpha else None
        s.L.decode(s.nd,len(s.mech),s.nq,s.R,P(a['slot']),P(a['mptr']),P(a['dptr']),P(a['dlist']),P(a['mobs']),P(a['mp']),P(a['bptr']),P(a['blist']),P(a['pptr']),P(a['pq']),
          P(a['vptr']),P(a['vlist']),P(a['vobs']),P(a['layer_end']),P(a['tptr']),P(a['tlist']),P(pl),D(s.tau if tau is None else tau),maxleak,K,D(delta),la,n,P(syn),(P(G) if alpha else None),P(llr),P(ev),threads)
        return llr,ev

class HWDecoder(Decoder):
    """Same recursion on hardware data: mechanisms from a DEM, leakage kicks from the patch geometry."""
    def __init__(s, dem, layout, anc, xtype, width=10):
        lay0=layout; nd=s.nd=len(lay0); R=s.R=int(lay0[:,1].max())   # rounds r = 0..T-1 leak windows, layer T = final readout
        key=np.lexsort((lay0[:,0],lay0[:,1])); s.key=key; pos=np.empty(nd,int); pos[key]=np.arange(nd); lay=lay0[key,1].astype(int)
        did={(int(c),int(r)):int(pos[i]) for i,(c,r) in enumerate(lay0)}
        M=dem_mechs(dem); P={}
        for (D,o),p in M.items(): P[(tuple(sorted(int(pos[x]) for x in D)),o)]=p
        mech=[(list(D),o,p) for (D,o),p in P.items() if D and p>1e-8]; mech.sort(key=lambda m:m[0][0])
        nb={}
        for c,q in enumerate(anc):
            for n in (q-1,q+1,q-width,q+width): nb.setdefault(n,[]).append(c)
        data=sorted(q for q,cs in nb.items() if len(cs)>=2); s.data=data; s.nb_checks=nb
        nq=s.nq=len(data)+len(anc); s.is_data=np.arange(nq)<len(data)
        def vec(ds):
            ds=tuple(sorted(did[x] for x in ds if x in did))
            if not ds: return 0
            o=1 if P.get((ds,1),0)>P.get((ds,0),0) else 0
            return sum(1<<x for x in ds)|(o<<nd)
        grp={}
        for r in range(R):
            for i,q in enumerate(data):
                cs=nb[q]; v=[vec([(c,r),(c,r+1)]) for c in cs]
                for t in (0,1):
                    cc=[c for c in cs if (c in xtype)==bool(t)]
                    if cc: v.append(vec([(c,r) for c in cc])); v.append(vec([(c,r+1) for c in cc]))
                grp[i,r]=[x for x in v if x]
            for c in range(len(anc)): grp[len(data)+c,r]=[x for x in [vec([(c,r),(c,r+1)])] if x]
        piv=[[] for _ in range(nd)]; birth=[[] for _ in range(nd)]; s.free=0
        for (q,r),vs in grp.items():
            basis={}
            for v in vs:
                while v:
                    l=(v&-v).bit_length()-1
                    if l in basis: v^=basis[l]
                    else: basis[l]=v; break
            if nd in basis: s.free+=1; basis.pop(nd)
            for l,v in basis.items(): piv[l].append((q,r,v))
            w=np.nonzero(lay==r)[0][-1]
            birth[min(min(basis) if basis else w,int(w))].append((q,r))
        s.pL=np.full(nq,1e-3); s.tau=10.; s.grp=grp; s.lay=lay
        s._finish(mech,piv,birth,lay,grp)
