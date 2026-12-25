"""Leak births in the middle of a round. A CZ gate that leaks qubit q also flips its partner, and only the later gates of that round see the leak.
helper (q, partner): born with its own rate, carries the kicks of the rest of the round plus the kick of the partner, then q is leaked from the next round on."""
import sys; from pairs5 import *; from lt7 import LT7; from cascade import cascade
from bl import gates
def side(c,m):
    """raw measured bit that belongs to each pivot (as in model5)"""
    dets,ob,mq=recs(c); lay=[]; l=-1; prev=False
    for i in c.flattened():
        if i.name in ('M','MZ','MX','MR'):
            if not prev: l+=1; prev=True
            lay+=[l]*len(i.targets_copy())
        elif i.name in ('TICK','CX','H','CZ','R'): prev=False
    pq,pr,pp=m.ip[9],m.ip[10],m.ip[8]; ps=np.full(max(m.np,1),-1)
    for i in range(m.nd):
        d=dets[m.key[i]]; top=max(lay[k] for k in d); last=[k for k in d if lay[k]==top]; fin=len(last)>1 or len(d)>2
        for p in range(pp[i],pp[i+1]):
            q=m.ids[pq[p]]; own=[k for k in d if mq[k]==q and lay[k]==pr[p]]
            if own: ps[p]=own[0]
            elif not fin: ps[p]=last[0]
    return ps
def cz_kicks(c,m,kids):
    """(helper index, round) -> kick vectors. kids: list of (qubit index, partner index) in the numbering of m"""
    X,tick,used,last=geometry(c); flat=list(c.flattened()); pos=np.empty(m.nd,int); pos[m.key]=np.arange(m.nd); ix={int(q):i for i,q in enumerate(m.ids[:len(used)])}; K={k:j for j,k in enumerate(kids)}; ts=sorted(tick); byr={}
    for i in ts: byr.setdefault(tick[i],[]).append(i)
    jobs=[]; need=set()
    for i,ins in enumerate(flat):
        if ins.name!='CZ' or any(x.is_sweep_bit_target for x in ins.targets_copy()): continue
        nxt=[t for t in ts if t>i]
        if not nxt: continue
        r=tick[nxt[0]]; t=[ix[x.value] for x in ins.targets_copy()]
        for x,y in list(zip(t[::2],t[1::2]))+list(zip(t[1::2],t[::2])):
            if (x,y) in K:
                T=[u for u in byr[r] if u>i]; jobs.append((K[x,y],r,x,y,T)); need|={(u,x) for u in T}|{(T[0],y)}
    V={g:v[0] for g,v in kick_vectors(flat,[(u,int(m.ids[q]),P,(u,q,P)) for u,q in sorted(need) for P in 'XZ'],c.num_qubits,m.nd,pos).items()}; out={}
    for j,r,x,y,T in jobs:
        a=gates([V[(u,x,P)] for u in T for P in 'XZ']); a+= [v for v in (V[(T[0],y,'X')],V[(T[0],y,'Z')]) if v]; out.setdefault((j,r),[]).extend(a)
    return {k:sorted(v,key=lambda z:bin(z).count('1')) for k,v in out.items()}
def cz_pairs(c,m,data_only=True):
    X,tick,used,last=geometry(c); ix={int(q):i for i,q in enumerate(m.ids)}; anc={(float(x),float(y)) for x,y,z in m.xyz[:,:3] if 2<=z<=m.last-2}; co=c.get_final_qubit_coordinates(); isa=[(float(co[int(q)][0]),float(co[int(q)][1])) in anc for q in m.ids]; s=set()
    for i in c.flattened():
        if i.name=='CZ' and not any(x.is_sweep_bit_target for x in i.targets_copy()):
            t=[ix[x.value] for x in i.targets_copy()]; s|=set(zip(t[::2],t[1::2]))|set(zip(t[1::2],t[::2]))
    return sorted((x,y) for x,y in s if not (data_only and isa[x])),isa
WHEN=lambda last,edge=3:(lambda l:('s',int(l)) if l<edge else (('e',last-int(l)) if last-l<edge else ('b',0)))
def add_kids(c,m,kids):
    """LT5 model + helpers -> LT7 model"""
    n0=m.nq; g=dict(m.grp); par={n0+j:x for j,(x,y) in enumerate(kids)}; [g.__setitem__((n0+j,r),v) for (j,r),v in cz_kicks(c,m,kids).items()]; nq=n0+len(kids)
    b=LT7(m.nd,m.mech,g,nq,m.R,m.lay,np.full(nq,1e-3),np.full(nq,20.),parent=par); b.key=m.key; b=b.prep(); assert len(b.mech)==len(m.mech) and all(x[0]==y[0] and x[1]==y[1] for x,y in zip(b.mech,m.mech))
    for k in ('dm','xyz','last','order','nmeas','ck'): setattr(b,k,getattr(m,k))
    b.n0=n0; b.kids=list(kids); b.ids=np.concatenate([m.ids,[m.ids[x] for x,y in kids]]).astype(int); b.par=np.array([-1]*n0+[x for x,y in kids],np.int32); w=WHEN(m.last); pq,pr,pp=b.ip[9],b.ip[10],b.ip[8]; b.kk=[None]*b.np; Y=m.xyz
    name=lambda q:q if q<n0 else ('h',)+tuple(kids[q-n0])
    for i in range(b.nd):
        for p in range(pp[i],pp[i+1]): b.kk[p]=(name(int(pq[p])),w(pr[p]),float(Y[i,0]),float(Y[i,1]),int(Y[i,2])-int(pr[p]))
    b.prep5(m.ms,side(c,b)); return b
class P7(P5):
    """parameters with helpers; rates of helpers live in the same arrays b0, b, d (d = 1)"""
    def __init__(s,models,side=SIDE):
        super().__init__(models,side); m=next(iter(models.values())); s.n0=m.n0; s.kids=m.kids; nq=m.nq; s.H=np.zeros((nq,nq)); s.H[np.arange(s.n0,nq),[x for x,y in m.kids]]=1; s.d[s.n0:]=1
    def args(s,m,r): 
        s.d[s.n0:]=1; a=super().args(m,r); a['H']=s.H; return a
    def start(s,old,share=.2):
        """from a fit without helpers: births split between the idle part and the gates"""
        for k,i in old.ci.items(): 
            if k in s.ci: s.p[s.ci[k]]=old.p[i]
        for k,i in old.ki.items(): s.t[s.ki[k]]=old.t[i]
        n=s.n0; cnt=np.zeros(n); [cnt.__setitem__(x,cnt[x]+1) for x,y in s.kids]; s.b0[:n]=old.b0; s.d[:n]=old.d; f=np.where(cnt>0,share,1.); s.b[:n]=old.b*f
        for j,(x,y) in enumerate(s.kids): s.b[n+j]=old.b[x]*(1-share)/cnt[x]; s.b0[n+j]=s.b[n+j]
        return s
class Old: pass
def oldfit(f):
    z=pickle.load(open(f,'rb')); o=Old(); [setattr(o,k,v) for k,v in z['par'].items()]; o.ci={k:i for i,k in enumerate(z['ci'])}; return o,z['cl']
