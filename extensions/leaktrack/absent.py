"""A leaked data qubit is absent, not random. Its gates do nothing except a phase on the check, which flips the check with some chance.
While it is away, the two checks of the same kind next to it can still agree: their product (super-stabilizer) does not need the missing qubit.
In the language of kicks: between two gates of the leaked qubit with checks of the same kind, with no gate of the other kind in between, its value does not change.
So that kick gets its own learned chance, instead of 1/2. All other kicks stay uniform. The rule follows from the order of the gates, nothing is searched.
absent.py sample basis start.pkl out.pkl rounds its shots eta absent|old"""
from vg import *
import copy
def links(vs):
    """kicks X, Z at every tick of one round -> (uniform kicks, kicks with a learned chance)"""
    X,Z=vs[0::2],vs[1::2]; k=[X[0],Z[0]]; seg=[[[k[0],False]],[[k[1],False]]]
    for x,z in zip(X[1:],Z[1:]):
        if sorted((x,z))==sorted(k): continue
        for a in (0,1):
            if k[a] in (x,z): n=z if x==k[a] else x; seg[1-a].append([n,False]); seg[a][-1][1]=True; k[1-a]=n; break
        else: return None
    for s in seg:
        if len(s)>1: s[0][1]=s[-1][1]=s[0][1] or s[-1][1]
    return [v for s in seg for v,f in s if f and v],[v for s in seg for v,f in s if not f and v]
def absent_groups(c,m):
    """{(data qubit in model numbering, round): (uniform, learned)}"""
    X,tick,used,last=geometry(c); flat=list(c.flattened()); pos=np.empty(m.nd,int); pos[m.key]=np.arange(m.nd); mp={int(q):i for i,q in enumerate(m.ids)}; co={q:tuple(int(v) for v in a) for q,a in c.get_final_qubit_coordinates().items()}; dq=[q for q in mp if sum(co[q])%2==0]
    ks=[(i,q,Pl,(q,r)) for i,r in sorted(tick.items()) for q in dq for Pl in 'XZ']; V=kick_vectors(flat,ks,c.num_qubits,m.nd,pos); return {(mp[q],r):links(v) for (q,r),v in V.items()}
def lead(vs):
    b={}
    for v in vs:
        while v:
            l=(v&-v).bit_length()-1
            if l in b: v^=b[l]
            else: b[l]=v; break
    return b
def swap(m,A):
    """the same model with the new basis for the data qubits; also returns for every changed pivot if it is uniform"""
    g=dict(m.grp); uni={}
    for k,a in A.items():
        if a is None or k not in g or not g[k]: continue
        U,B=a; old=lead(g[k]); new=lead(U+B+list(g[k])); assert set(old)==set(new),(k,sorted(old),sorted(new)); nu=set(lead(U)); g[k]=U+B+list(g[k])
        for l,v in new.items(): uni[k[0],k[1],l]=(l in nu,v!=old[l])
    m2=copy.copy(m); m2.grp=g; return m2,uni
def setupA(S,b,rs,evs,fit,E=None,kind='absent'):
    old,M0=restore(S,P,b,fit,rs); C={r:circ(S,b,r) for r in rs}; E=E or {r:gate_events(C[r],M0[r]) if len(evs) else {} for r in rs}; U={}
    if kind=='absent':
        for r in rs: M0[r],U[r]=swap(M0[r],absent_groups(C[r],M0[r]))
    M={r:addgate(M0[r],E[r],evs) for r in rs}; mp={int(q):i for i,q in enumerate(M0[rs[0]].ids)}; return PV(M,old,[(mp[g[0]],g) for g in evs]),M,U
def classes(M,U):
    """class key -> (uniform, vector changed) for the kicks of real data qubits"""
    o={}
    for r,m in M.items():
        pp,pq,pr=m.ip[8],m.ip[9],m.ip[10]
        for i in range(m.nd):
            for p in range(pp[i],pp[i+1]):
                k=(int(pq[p]),int(pr[p]),i)
                if k in U[r]: o.setdefault(m.kk[p],set()).add(U[r][k])
    return o
def loadA(S,b,rs,z,fit,kind='absent',fresh=False):
    """fresh: the start values come from a model with the old basis"""
    pv,M,U=setupA(S,b,rs,z['ev'],fit,kind=kind); pr=pv.o; ic={k:i for i,k in enumerate(z['ci'])}; ik={k:i for i,k in enumerate(z['ki'])}
    for k,i in pr.ci.items():
        if k in ic: pr.p[i]=z['p'][ic[k]]
    for k,i in pr.ki.items():
        if k in ik: pr.t[i]=z['t'][ik[k]]
    pr.b0,pr.b,pr.d,pv.h=z['b0'].copy(),z['b'].copy(),z['d'].copy(),z['h'].copy(); fixF(pr); cl=classes(M,U) if kind=='absent' else {}
    if fresh and kind=='absent':
        n=[0,0,0]
        for k,s in cl.items():
            i=pr.ki.get(k)
            if i is None: continue
            u=all(x[0] for x in s); ch=any(x[1] for x in s); n[0]+=1; n[1]+=ch; n[2]+=not u
            if ch: pr.t[i]=.5
            if not u: pr.t[i]=[[.35,.65][q] if 0 else .5 for q in (0,1)] if pr.t[i].ndim==1 and 0 else pr.t[i]
        print('kick classes of data qubits',n[0],'changed',n[1],'with a learned chance',n[2],flush=True)
    return pv,M,cl
if __name__=='__main__':
    S,b,start,out,rs,its,nb,eta,kind=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],[int(x) for x in sys.argv[5].split(',')],int(sys.argv[6]),int(sys.argv[7]),float(sys.argv[8]),sys.argv[9]; log=lambda *a:print(*a,flush=True); t0=time.time()
    fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(start,'rb')); pv,M,cl=loadA(S,b,rs,z,fit,kind,fresh=True); co={q:tuple(int(v) for v in a) for q,a in circ(S,b,rs[0]).get_final_qubit_coordinates().items()}; nm=lambda g:'%s-%s/%d'%(''.join(map(str,co[g[0]])),''.join(map(str,co[g[1]])),g[2]); log('set up in %.0f s'%(time.time()-t0)); tr={r:data(S,P,b,r,0,20000) for r in rs}
    em(pv,M,tr,its,nb,eta,55,log,[nm(g) for g in z['ev']]); q=pack(pv,z['ev'],rs); q['kind']=kind; pickle.dump(q,open(out,'wb')); pr=pv.o
    if cl:
        res=[]
        for k,s in cl.items():
            i=pr.ki.get(k)
            if i is not None and k[1][0]=='b' and not all(x[0] for x in s): res.append((abs(pr.t[i][0,1]-.5)+abs(pr.t[i][1,0]-.5),co[int(M[rs[0]].ids[k[0]])],k[2:],pr.t[i]))
        for x in sorted(res,key=lambda x:-x[0])[:24]: log('qubit',x[1],'pivot',tuple(int(round(v)) for v in x[2]),'flips with chance %.2f (from 0) %.2f (from 1)'%(x[3][0,1],x[3][1,0]))
