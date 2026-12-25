"""The same model as gpipe.models, built much faster and with little memory.
The old way lists every pair of faults again for every round. Here I list them once in a short memory (13 rounds), note at which distance from the start and from the end each pair class can happen, and copy the classes to every round of the long memory.
use: import fastmodel; fastmodel.on()"""
import os, pickle, numpy as np, gpipe
from pairs import extend5
REF=13; EDGE=4   # the reference memory, and how many rounds at each end are treated on their own
_R={}
def where(S,patch,b,cl,ref=REF):
    """class -> (set of start offsets < EDGE, True if it happens in the middle, set of end offsets < EDGE), read off the model of the reference memory built the old way"""
    k=(S,patch,b,ref)
    if k in _R: return _R[k]
    m=gpipe._pack_old(S,patch,b,ref,cl); T=int(m.xyz[:,2].max()); W={c:(set(),set(),set()) for c in cl}
    for (D,o,p),k2 in zip(m.mech,m.ck):
        if k2 in W: t=int(min(m.xyz[x,2] for x in D)); W[k2][0].add(t); W[k2][2].add(T-t)
    out={}
    for c,(a,_,e) in W.items():
        mid=[t for t in range(EDGE,T-EDGE+1)]; n=sum(t in a for t in mid); assert n in (0,len(mid)),(c,sorted(a)); out[c]=({t for t in a if t<EDGE},n>0,{t for t in e if t<EDGE})
    _R[k]=out; return out
def places(m,W):
    ix={(float(x),float(y),int(t)):i for i,(x,y,t) in enumerate(m.xyz[:,:3])}; T=int(m.xyz[:,2].max()); have={(tuple(D),o) for D,o,p in m.mech}; r=[]
    for k,(a,mid,e) in W.items():
        _,o,pat=k
        for t in range(T+1):
            if not (t in a if t<EDGE else (T-t) in e if T-t<EDGE else mid): continue
            D=[ix.get((x,y,t+dl)) for x,y,dl in pat]; assert None not in D; D=tuple(sorted(D))
            if (D,o) not in have: r.append((list(D),o))
    return r
def pack_fast(S,patch,b,r,cl):
    if not cl or r<=2*EDGE+4: return gpipe._pack_old(S,patch,b,r,cl)
    m=gpipe.model5(S,patch,b,r); return extend5(m,places(m,where(S,patch,b,cl)))
if not hasattr(gpipe,'_pack_old'): gpipe._pack_old=gpipe.pack
def on(): gpipe.pack=pack_fast
