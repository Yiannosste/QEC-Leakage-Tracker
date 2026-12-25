"""Leaks that are born in a CZ gate. When a CZ goes wrong, |11> turns into |02>: one qubit leaks and its partner falls from 1 to 0.
So the leak starts together with a bit flip on the partner, and the later gates of the round spread that flip (a hook error). The pattern follows from the circuit alone, nothing is searched.
One virtual qubit per (gate, side): it lives one round, flips the partner's pattern for sure, scrambles what the leaked qubit touches in the rest of the round, and hands the leak over with chance h."""
from vq import *
from lt2 import kick_vectors
from boston import geometry
def reduce(vs,bas):
    out=[]
    for v in vs:
        while v:
            l=(v&-v).bit_length()-1
            if l in bas: v^=bas[l]
            else: bas[l]=v; out.append(v); break
    return out
def gates_of(c):
    """[(instruction index, round, layer, [(q1, q2), ...])]"""
    X,tick,used,last=geometry(c); flat=list(c.flattened()); r=None; out=[]; lay={}
    for i,x in enumerate(flat):
        if i in tick: r=tick[i]
        if x.name in('CZ','CX') and not any(t.is_sweep_bit_target for t in x.targets_copy()):
            t=[y.value for y in x.targets_copy()]; rr=r if r is not None else 0; lay[rr]=lay.get(rr,0)+1; out.append((i,rr,lay[rr],list(zip(t[::2],t[1::2]))))
    return flat,tick,out
def gate_events(c,m):
    """{(leaking qubit, partner, layer): {round: (scrambled patterns, partner flip)}} in the model's detector order, qubits by their number in the circuit"""
    flat,tick,G=gates_of(c); pos=np.empty(m.nd,int); pos[m.key]=np.arange(m.nd); ks=[]; tr={}
    for i,r in tick.items(): tr.setdefault(r,[]).append(i)
    for i,r,l,P in G:
        for x,y in P:
            for a,b in((x,y),(y,x)):
                g=(a,b,l,r); ks+=[(i+1,b,'X',g),(i+1,b,'Z',g)]+[(j,a,q,g) for j in [i+1]+[t for t in tr[r] if t>i+1] for q in 'XZ']
    V=kick_vectors(flat,ks,c.num_qubits,m.nd,pos); out={}
    order={}
    for i,q,P,g in ks: order.setdefault(g,[]).append((q,P))
    for g,v in V.items():
        a,b,l,r=g; bas={}; flip=v[0]; U=reduce(sorted((w for w in v[1:] if w),key=lambda w:bin(w).count('1')),bas); F=reduce([flip],bas); out.setdefault((a,b,l),{})[r]=(U,F[0] if F else 0)
    return out
if __name__=='__main__':
    S,b,r=sys.argv[1],sys.argv[2],int(sys.argv[3]); p='d5_at_q5_5'; c=stim.Circuit.from_file(path(S,p,b,r)+'/circuit_noisy_si1000.stim'); m=model5(S,p,b,r) if 'model5' in globals() else None
    t=time.time(); E=gate_events(c,m); co={q:tuple(int(v) for v in a) for q,a in c.get_final_qubit_coordinates().items()}; print('events',len(E),'%.1f s'%(time.time()-t)); mid=r//2; n=0
    f=lambda v:[(int(round(m.xyz[d,0])),int(round(m.xyz[d,1])),int(m.xyz[d,2])-mid) for d in range(m.nd) if v>>d&1]+(['LOG'] if v>>m.nd&1 else [])
    for (a,b_,l),d in sorted(E.items(),key=lambda x:(co[x[0][0]],x[0][2])):
        U,F=d[mid]; vis=[x for x in f(F)]; n+=bool(F)
        if co[a] in((7,5),(4,6),(7,3)): print(co[a],'with',co[b_],'layer',l,'| flip',vis,'| scrambled',[f(u) for u in U])
    print('visible',n,'by leaking qubit type: data',sum(bool(d[mid][1]) for (a,_,_),d in E.items() if sum(co[a])%2==0),'check',sum(bool(d[mid][1]) for (a,_,_),d in E.items() if sum(co[a])%2))
