"""ibm_berlin stability runs (Lange et al., Zenodo 23335425), d=3: the model of berlin.py for a stability experiment.
Difference to memory: the logical bit is the product of the six X checks in the last round. No data qubit error can flip it, only a wrong reading of an X check in the last round.
Group g: 'base' = T5..T100 without rotation, '0.15'...'1.0' = T20 and T100 at one rotation angle. One noise model per group.
Test shots are locked: only stab_test.py opens them."""
import os,berlin; from berlin import *
import common
GROUPS={'base':[5,10,20,50,100],**{a:[20,100] for a in common.ALPHAS}}; P='stability_d3'; ALLOW_TEST=False; _suf=['']; CLK=0
def setg(g):
    _suf[0]='' if g=='base' else '_alpha'+g; berlin.RUNS=GROUPS[g]; berlin._c.clear(); return GROUPS[g]
berlin.load_run=lambda r,p:common.load_run(r+_suf[0],p)
anc,xt,data,nb=geo(P); XP=lambda sh:sum(c in xt for c,_ in sh)%2
"""The logical bit in the beam. The parity of all X detectors = (product of the X checks in the last round) x (the one in round 0). It is known, so I may decode the reading of round 0 instead of the last one:
new bit = old bit + parity of the X detectors, for shots, errors and kicks alike. Same sums, same decisions. But now the two answers part at the first round, so the beam sees them as two sectors and keeps both alive (flo)."""
_cl=berlin.classes
def classes(p):
    return {(wh,sh,o^XP(sh)):v for (wh,sh,o),v in _cl(p).items()}
_sh=berlin.shots; _xm={}
def shots(p,T,part):
    assert part!='test' or ALLOW_TEST,'test shots are locked'
    D,O=_sh(p,T,part); lay=patch_layout(p,f'T{T}'); return D,O^(D[:,np.isin(lay[:,0],list(xt))].sum(1)%2==1)
berlin.shots=shots; berlin.classes=classes
from lt11 import LT11 as _L
class LT11(_L):
    def run(s,dets,flo=1e-14,**k): return super().run(dets,flo=flo,**k)
BINS=[int(x) for x in os.environ.get('STAB_BINS','5,10,20,40,70').split(',') if x]
bn=lambda t:sum(t>=b for b in BINS)
def when(t,T):
    """the error rates of these runs grow with the round number, so bulk classes get one rate per block of rounds, and the last rounds one rate per run length"""
    return ('s',t) if t<EDGE else (('e',T-t,bn(T)) if T-t<EDGE else ('b',bn(t)))
berlin.when=when
PAIR=int(os.environ.get('STAB_PAIR','1')); HOOK=int(os.environ.get('STAB_HOOK','0')); KINDS=os.environ.get('STAB_KINDS','')  # KINDS: extra leak states per qubit, a = check qubits, d = data qubits. They enter as extra hidden qubits with their own rates and kicks
def lt5stab(nd,mm,grp,nq,R,lay,*a):
    """kicks of a leaked qubit, with the logical bit (= reading of round 0, see above).
    Data qubit: it touches exactly two X checks. While it is gone, each of the two readings is random but their product is still the right one (the leaked qubit drops out of it). So the first kick flips both readings together, and a second one flips a single reading. How often each of them happens is learned (t), .5/.5 = two independent random readings"""
    lay0=lt5stab.lay0[lt5stab.key]; pos={(int(c),int(r)):i for i,(c,r) in enumerate(lay0)}; bit=lambda c,r:(1<<pos[c,r]) if (c,r) in pos else 0; L=1<<nd
    rd=lambda c,r:bit(c,r)^bit(c,r+1)^(L if c in xt and r==0 else 0); g2={}; S=lambda l:sum(l) if l else 0
    for r in range(R):
        for i,q in enumerate(data):
            x=[c for c in nb[q] if c in xt]; z=[c for c in nb[q] if c not in xt]; assert len(x)==2
            v=([rd(x[0],r)^rd(x[1],r)] if PAIR else [rd(x[0],r)])+[rd(x[1],r)]+[rd(c,r) for c in z]+[S([bit(c,r+1) for c in z]),S([bit(c,r+1) for c in x])]; g2[i,r]=[w for w in v if w]
        for c in range(len(anc)):
            v=[rd(c,r)]
            if HOOK: v+=[S([bit(e,r+1) for e in nb[q] if (e in xt)!=(c in xt)]) for q in data if c in nb[q]]
            g2[len(data)+c,r]=[w for w in v if w]
    n=len(data); n0=nq
    for k in KINDS:
        src=range(n) if k=='d' else range(n,n0)
        for i in src:
            for r in range(R): g2[nq,r]=list(g2[i,r])
            nq+=1
    return LT11(nd,mm,g2,nq,R,lay,np.full(nq,1e-3),np.full(nq,20.))
def build(p,T,cl,extra,qual,key,lay0,anc_,xt_,data_,nb_,sup):
    """as berlin.build, but the found classes (extra) also exist cut off at the two ends of the run. Before the start a missing X detector means that the reading of round 0 is wrong, after the end it means nothing"""
    nd=len(lay0); pos=np.empty(nd,int); pos[key]=np.arange(nd); did={(int(c),int(r)):int(pos[i]) for i,(c,r) in enumerate(lay0)}; mech={}; ck={}
    def add(D,o,p,name):
        k=(tuple(sorted(D)),o)
        if D and k not in mech: mech[k]=max(p,1e-7); ck[k]=name
    for (wh,sh,o),q in cl.items():
        for t in range(T+1):
            if when(t,T)==wh:
                D=[did.get((c,t+dt)) for c,dt in sh]
                if None not in D: add(D,o,q,(wh,sh,o))
    for (sh,o),q in dict(extra).items():
        for t in range(-max(d for _,d in sh),T+1):
            I=[(c,t+d) for c,d in sh]; D=[did[x] for x in I if x in did]
            if len(D)==len(I): add(D,o,q,('x',sh,o,bn(t)))
            elif any(r<(1 if c in xt else 0) for c,r in I): add(D,sum(c in xt for (c,r) in I if (c,r) in did)%2,q,('xs',sh,o,t))
            else: add(D,0,q,('xe',sh,o,T-t,bn(T)))
    lt5stab.key=key; lt5stab.lay0=lay0; R=T; nq=len(data)+len(anc); mm=[(list(D),o,q) for (D,o),q in mech.items()]
    m=lt5stab(nd,mm,{},nq,R,lay0[key,1].astype(int)); m.key=key; m.ck=[ck[tuple(D),o] for D,o,q in m.mech]; m.TT=T; m.lab=lay0[key]
    pp,pq,pr=m.ip[8:11]; m.kk=[(int(pq[x]),int(m.lab[i,0]),int(m.lab[i,1]-pr[x]),when(int(pr[x]),T) if m.lab[i,1]>=T or pr[x]==0 else 'b') for i in range(nd) for x in range(pp[i],pp[i+1])]
    m.isd=np.arange(m.nq)<len(data); return m
_sw={}
def model(p,T,cl,extra=(),qual=None):
    qual=qual or Q; xy=np.array([(a//10,a%10) for a in anc])
    def one(t,sw):
        lay0=patch_layout(p,f'T{t}'); u=xy[lay0[:,0]]; a,b=[(u[:,0],u[:,1]),(u[:,1],u[:,0]),(u[:,0]+u[:,1],u[:,0]-u[:,1]),(u[:,0]-u[:,1],u[:,0]+u[:,1])][sw]
        return build(p,t,cl,extra,qual,np.lexsort((b,a,lay0[:,1])),lay0,anc,xt,data,nb,set())
    k=len(extra)
    if k not in _sw: _sw[k]=int(np.argmin([one(10,sw).mean_width for sw in range(4)]))
    m=one(T,_sw[k]); m.sw=_sw[k]; m.prep(); m.prep5(); return m
Q=dict(sup=set(),hook=0)
def par(M,z=None):
    pr=Par(M); n=len(data); n0=n+len(anc); kd={i:('d' if i<n else 'a',i,0) for i in range(n0)}; j=n0
    for x,k in enumerate(KINDS):
        for i in (range(n) if k=='d' else range(n,n0)): kd[j]=(k,i,KINDS[:x+1].count(k)); j+=1
    m=next(iter(M.values())); od={c:i for i,(c,r) in enumerate(m.lab) if r==1}
    for (q,c,dt,w),i in pr.ki.items():
        k,q0,v=kd[q]
        if k=='d' and v==0 and PAIR and dt==0 and c in xt and od[c]==max(od[x] for x in nb[data[q0]] if x in xt): pr.t[i]=.15,.85 # start: the single reading of a data qubit is flipped rarely, so the product of the two is right
        if k=='a' and v==1: pr.t[i]=.1,.1 # start: a check that is stuck, its detector stays quiet
        if k=='a' and v==2: pr.t[i]=.9,.9 # start: a check that flips every round
    return pr.load(z) if z else pr
SV=[(1e-3,1000,3.),(1e-4,1000,0.)]
def fails(M,pr,part,n,leak=True,levels=SV,thr=4,save=None):
    f={}; ev={}; L={}
    for T in M:
        D,O=shots(P,T,part); ix=np.linspace(0,len(D)-1,min(n,len(D))).astype(int); l,e=decode(M[T],pr.args(M[T]),D[ix],not leak,levels=levels,flo=1e-14,thr=thr); f[T]=int(((l>0)!=O[ix]).sum()); ev[T]=round(float(np.maximum(e,-1e3).mean()),3); L[T]=round(float(np.logaddexp(0,-np.where(O[ix],1,-1)*l).mean()),4)
        if save is not None: save[f'l{T}']=l.astype(np.float32)
    return f,ev,L
