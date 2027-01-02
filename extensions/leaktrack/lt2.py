"""Leak-tracking decoder: model builder (any Stim circuit, or a DEM plus leak kicks) and wrapper around lt2.cpp."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import ctypes, os, subprocess, numpy as np, stim
H = os.path.dirname(os.path.abspath(__file__))
def lib(name='lt2'):
    so, src = f'{H}/lib{name}.so', f'{H}/{name}.cpp'
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.check_call(['g++','-O3','-march=native','-ffast-math','-fno-finite-math-only','-fopenmp','-shared','-fPIC','-o',so,src])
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
NOISE={'X_ERROR','Y_ERROR','Z_ERROR','DEPOLARIZE1','DEPOLARIZE2','PAULI_CHANNEL_1','PAULI_CHANNEL_2','E','CORRELATED_ERROR','ELSE_CORRELATED_ERROR'}
MEAS={'M','MR','MX','MY','MZ','MRX','MRY','MRZ'}
def kick_vectors(flat, kicks, nq, nd, pos, chunk=1<<15):
    """kicks = [(instruction index, qubit, 'X'|'Z', group)]; returns {group: [detector bit mask, bit nd = logical]}"""
    out={}
    for c0 in range(0,len(kicks),chunk):
        ks=kicks[c0:c0+chunk]; B=-(-len(ks)//64)*64; by={}
        for a,(i,q,P,g) in enumerate(ks): by.setdefault(i,{}).setdefault(P,[]).append((a,q))
        sim=stim.FlipSimulator(batch_size=B,num_qubits=nq,disable_stabilizer_randomization=True)
        for i,ins in enumerate(flat):
            for P,l in by.get(i,{}).items():
                m=np.zeros((nq,B),bool)
                for a,q in l: m[q,a]=True
                sim.broadcast_pauli_errors(pauli=P,mask=m,p=1.0)
            if ins.name in NOISE: continue
            if ins.name in MEAS: ins=stim.CircuitInstruction(ins.name,ins.targets_copy(),[])
            sim.do(ins)
        DF=sim.get_detector_flips()[:,:len(ks)]; OF=sim.get_observable_flips()[0,:len(ks)]
        dd,aa=np.nonzero(DF); V=[0]*len(ks)
        for x,a in zip(dd,aa): V[a]|=1<<int(pos[x])
        for a,(i,q,P,g) in enumerate(ks): out.setdefault(g,[]).append(V[a]|(1<<nd if OF[a] else 0))
    return out
class LT:
    """steps = detectors in elimination order. mech = [(sorted steps, obs, p)], grp = {(qubit, round): [kick masks]}, lay = layer of each step"""
    def __init__(s, nd, mech, grp, nq, R, lay, pL, tau, compat=False, parent=None):
        s.nd,s.nq,s.R=nd,nq,R; s.pL=np.broadcast_to(np.asarray(pL,float),(nq,)).copy(); s.tau=np.broadcast_to(np.asarray(tau,float),(nq,)).copy(); s.lay=np.asarray(lay)
        mech=sorted([m for m in mech if m[0] and m[2]>0],key=lambda m:m[0][0]); s.mech=mech; nm=len(mech); s.free_logical=0
        assert max(len(m[0]) for m in mech)<=16
        piv=[[] for _ in range(nd)]; lead={}
        for g,vs in grp.items():
            basis={}
            for v in vs:
                while v:
                    l=(v&-v).bit_length()-1
                    if l in basis: v^=basis[l]
                    else: basis[l]=v; break
            if nd in basis: s.free_logical+=1; basis.pop(nd)
            lead[g]=sorted(basis)
            for l,v in basis.items(): piv[l].append((g[0],g[1],v))
        birth=[[] for _ in range(nd)]; exp=[[] for _ in range(nd)]
        if compat:
            for (q,r),L in lead.items():
                if not L: continue
                birth[min(L[0],int(np.nonzero(s.lay==r)[0][-1]))].append((q,r))
            F=2
            for (q,r),L in lead.items():
                if L: exp[int(np.nonzero(s.lay==min(r+1,s.lay.max()))[0][-1])].append((q,r))
        else:
            F=1; byq={}
            for (q,r),L in lead.items(): byq.setdefault(q,{})[r]=L
            if parent: # helper c of parent p: p decides round r before c does, c decides round r before p decides round r+1
                fst={}; 
                for q,d in byq.items():
                    b={}; nx=nd
                    for r in range(R-1,-1,-1):
                        if d.get(r): nx=min(nx,d[r][0])
                        if nx<nd: b[r]=nx
                    fst[q]=b
                kids={}; [kids.setdefault(p,[]).append(c) for c,p in parent.items()]
                for p,cs in kids.items():
                    nx=nd
                    for r in range(R-1,-1,-1):
                        nx=min([nx]+[fst[x][r] for x in [p]+cs if r in fst.get(x,{})]); 
                        if nx<nd: fst.setdefault(p,{})[r]=nx
                    for c in cs:
                        for r in list(fst.get(c,{})): fst[c][r]=min(fst[c][r],fst.get(p,{}).get(r+1,nd))
                for q,d in byq.items():
                    b=fst[q]; bp=fst.get(parent[q],{}) if q in parent else {}; e={r:max((d.get(r) or [0])+[b[r],b.get(r+1,0),bp.get(r+1,0)]) for r in b}
                    for r in b: birth[b[r]].append((q,r)); exp[e[r]].append((q,r)); F=max(F,1+sum(1 for x in b if x>r and b[x]<=e[r]))
                byq={}
            for q,d in byq.items():
                rs=[r for r in range(R) if any(d.get(x) for x in range(r,R))]; b={}; nx=nd
                for r in reversed(rs): 
                    if d.get(r): nx=min(nx,d[r][0])
                    b[r]=nx
                e={}
                for r in rs: e[r]=max([d[r][-1]] if d.get(r) else [b[r]]); e[r]=max(e[r],b[r],b.get(r+1,0)); birth[b[r]].append((q,r)); exp[e[r]].append((q,r))
                for r in rs: F=max(F,1+sum(1 for x in rs if x>r and b[x]<=e[r]))
            for i in range(nd): birth[i].sort(key=lambda x:(x[1],x[0]))
        s.F=F; assert (nq+1)<<F<65536
        # openings, slots
        first=np.arange(nd)
        for m in mech:
            for d in m[0]: first[d]=min(first[d],m[0][0])
        flat_p=[(q,r,[d for d in range(i,nd) if v>>d&1],v>>nd&1) for i in range(nd) for q,r,v in piv[i]]
        for p in flat_p:
            for d in p[2]: first[d]=min(first[d],p[2][0])
        openers=[[] for _ in range(nd)]; 
        for d in range(nd): openers[first[d]].append(d)
        slot=np.zeros(nd,int); free=list(range(255)); used=0; w=[]
        import heapq
        for i in range(nd):
            for d in openers[i]: slot[d]=heapq.heappop(free); used+=1
            w.append(used); heapq.heappush(free,slot[i]); used-=1
        s.width=max(w); s.mean_width=float(np.mean(w)); W=1
        while slot.max()>=64*W-1: W+=1
        s.W=W; assert W<=4
        touch=[[] for _ in range(nd)]
        for a,m in enumerate(mech):
            for d in m[0]: touch[d].append(a)
        mpt=np.zeros(nd+1,int); 
        for m in mech: mpt[m[0][0]+1]+=1
        mpt=np.cumsum(mpt); cnt=np.zeros(nd,int); up=[[] for _ in range(nd)]
        for i in range(nd):
            t=set(openers[i])|{i}
            for a in range(mpt[i],mpt[i+1]):
                for d in mech[a][0]: cnt[d]+=1; t.add(d)
            up[i]=[(d,cnt[d]-1) for d in sorted(t)]
        cp=lambda L:np.concatenate([[0],np.cumsum([len(x) for x in L])]).astype(np.int32); A=lambda x:np.array(x if len(x) else [0],dtype=np.int32); fl=lambda L,k:A([x[k] for l in L for x in l])
        tp=cp(touch); gl=[[] for _ in range(nq*R)]
        for (q,r),L in lead.items(): 
            pr=set(lead.get((q,r-1),[])); gl[q*R+r]=[(d,0 if d in pr else 1) for d in L]
        s.ip=[A(slot),A(mpt),cp([m[0] for m in mech]),A([d for m in mech for d in m[0]]),A([m[1] for m in mech]),cp(birth),fl(birth,0),fl(birth,1),cp(piv),A([p[0] for p in flat_p]),A([p[1] for p in flat_p]),
              cp([p[2] for p in flat_p]),A([d for p in flat_p for d in p[2]]),A([p[3] for p in flat_p]),cp(exp),fl(exp,0),fl(exp,1),cp(openers),A([d for o in openers for d in o]),tp,A([a for t in touch for a in t]),
              cp(up),fl(up,0),A([(tp[d]+c if c>=0 else -1) for u in up for d,c in u]),A(s.lay),cp(gl),fl(gl,0),fl(gl,1),None]
        seen=np.zeros(nd,int); dp=[]
        for m in mech:
            for d in m[0]: dp.append(int(tp[d])+int(seen[d])); seen[d]+=1
        s.ip[-1]=A(dp)
        s.mp=np.array([m[2] for m in mech]); s.L=lib(); s.lead=lead; s.key=None; s.rho=None; s.grp=grp
    @classmethod
    def from_circuit(cls, c, pL=1e-3, tau=10., order='x', dem=None, compat=False, leakable=None, pos_xyz=None, tick_rounds=None):
        """kicks: a random Pauli on the leaked qubit at every TICK. tick_rounds: {instruction index of TICK: round}"""
        from leaky_sampler import LeakySampler
        nd=c.num_detectors; flat=list(c.flattened())
        if tick_rounds is None:
            S=LeakySampler(c); nq,R=S.nq,S.rounds; leakable=S.leakable if leakable is None else leakable; ends=set(S.round_end); r=0; tick_rounds={}
            for i,ins in enumerate(flat):
                if ins.name=='TICK' and i>=S.started_at and r<R: tick_rounds[i]=r
                if i in ends: r+=1
        else: nq=c.num_qubits; R=max(tick_rounds.values())+1
        if pos_xyz is None: co=c.get_detector_coordinates(); pos_xyz=np.array([co[i] for i in range(nd)])
        X=np.asarray(pos_xyz,float); key=np.lexsort((X[:,1],X[:,0],X[:,2])) if order=='x' else np.lexsort((X[:,0],X[:,1],X[:,2]))
        pos=np.empty(nd,int); pos[key]=np.arange(nd); lay=X[key,2].astype(int)
        mech=[(sorted(int(x) for x in pos[list(D)]),o,p) for (D,o),p in dem_mechs(dem if dem is not None else c.detector_error_model(approximate_disjoint_errors=True)).items() if D and p>0]
        grp=kick_vectors(flat,[(i,q,P,(q,r)) for i,r in tick_rounds.items() for q in range(nq) if leakable[q] for P in 'XZ'],nq,nd,pos)
        s=cls(nd,mech,grp,nq,R,lay,np.where(leakable,pL,0.),tau,compat); s.key=key; return s
    def v1_guide(s,syn,alpha,tau,lag=None):
        if s.rho is None:
            q=np.zeros(s.nd)
            for D,o,p in s.mech:
                for d in D: q[d]=q[d]*(1-p)+p*(1-q[d])
            s.rho=np.clip(q,.01,.4); s.nb=np.zeros((s.nq,s.R,s.nd),np.float32)
            for (q,r),vs in s.grp.items():
                for v in vs:
                    for x in range(s.nd):
                        if v>>x&1: s.nb[q,r,x]=1
        llr=np.where(syn>0,np.log(.5/s.rho),np.log(.5/(1-s.rho))).astype(np.float32); em=np.einsum('qrx,nx->nqr',s.nb/2,llr,optimize=True)
        n,Q,R=em.shape; out=np.ones((n,Q,R),np.float32)
        for r in range(R-1,-1,-1):
            hi=R-1 if lag is None else min(R-1,r+lag); L=np.ones((n,Q))
            if lag is None:
                if r<R-1: L=(1-1/tau)*np.exp(em[:,:,r+1])*prev+1/tau
                prev=L
            else:
                for k in range(hi,r,-1): L=(1-1/tau)*np.exp(em[:,:,k])*L+1/tau
            out[:,:,r]=np.clip(L,1e-3,1e6)**alpha
        return np.ascontiguousarray(out.astype(np.float32))
    def decode(s,dets,K=300,delta=1e-7,kappa=0.,dcut=0.,la=3,alpha=1.,alpha2=1.,maxleak=8,guide=1,lag=None,sched=1,threads=1,pL=None,tau=None,mp=None,work=False):
        syn=np.ascontiguousarray((dets if s.key is None else dets[:,s.key]).astype(np.uint8)); n=len(syn); llr=np.zeros(n); ev=np.zeros(n); wk=np.zeros(n)
        P=lambda x:x.ctypes.data_as(ctypes.c_void_p); pl=np.ascontiguousarray(s.pL if pL is None else np.where(s.pL>0,pL,0.),dtype=float); ta=np.ascontiguousarray(s.tau if tau is None else np.broadcast_to(np.asarray(tau,float),(s.nq,)),dtype=float)
        m=np.ascontiguousarray(s.mp if mp is None else mp,dtype=float); G=s.v1_guide(syn,alpha,ta[0],lag) if guide==0 and alpha and pl.max()>0 else None
        ip=(ctypes.c_void_p*len(s.ip))(*[P(x) for x in s.ip]); dp=(ctypes.c_void_p*3)(P(m),P(pl),P(ta))
        dim=np.array([s.nd,len(s.mech),s.nq,s.R,s.F,s.W],np.int32); ci=np.array([K,la,maxleak,guide,-1 if lag is None else lag,sched],np.int32); cd=np.array([delta,kappa,alpha,alpha2,dcut],float)
        s.L.lt2(P(dim),ip,dp,P(ci),P(cd),n,P(syn),(P(G) if G is not None else None),P(llr),P(ev),P(wk),threads)
        return (llr,ev,wk) if work else (llr,ev)
