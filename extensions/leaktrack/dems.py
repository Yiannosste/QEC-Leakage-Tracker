"""Error models of other people in my sum, and my error model in other people's decoders (used by whatgains.py and whatgainsw.py)"""
import numpy as np,stim,pymatching
from lt3 import LT3; from lt5 import LT5; from lt11 import as11; from vq import cas
def edges(c):
    """known edges (at most two detectors) of the circuit, to cut bigger errors into edges"""
    E={}
    for i in c.detector_error_model(decompose_errors=True,ignore_decomposition_failures=True).flattened():
        if i.type!='error': continue
        q=[set(),0]
        for t in list(i.targets_copy())+[None]:
            if t is None or t.is_separator():
                if 0<len(q[0])<3: E.setdefault(frozenset(q[0]),set()).add(q[1])
                q=[set(),0]
            elif t.is_relative_detector_id(): q[0]^={t.val}
            else: q[1]^=1
    return E
def todem(m,mp,E):
    """my error classes as a Stim error model whose errors are cut into edges"""
    dem=stim.DetectorErrorModel(); lost=0.
    def split(d,o):
        if not d: return [] if o==0 else None
        x=d[0]
        for k in range(len(d)):
            e=frozenset((x,d[k])); rest=[y for y in d if y not in e]
            for u in E.get(e,()):
                z=split(rest,o^u)
                if z is not None: return [(e,u)]+z
    for (d,o,_),q in zip(m.mech,mp):
        if q<=1e-9: continue
        d=[int(m.key[x]) for x in d]; z=[(frozenset(d),int(o))] if len(d)<3 else split(d,int(o))
        if z is None: lost+=q; continue
        T_=[]
        for k,(e,u) in enumerate(z): T_+=([stim.target_separator()] if k else [])+[stim.target_relative_detector_id(x) for x in sorted(e)]+([stim.target_logical_observable_id(0)] if u else [])
        dem.append('error',float(q),T_)
    return dem,lost/mp.sum()
def match(dem,D): return pymatching.Matching.from_detector_error_model(dem,enable_correlations=True).decode_batch(D.astype(np.uint8),enable_correlations=True)[:,0].astype(bool)
def summ(c,dem,D,**k):
    """my sum without leaked qubits on any Stim error model of the circuit c"""
    co=c.get_detector_coordinates(); m=LT3.from_circuit(c,pL=1e-3,tau=10.,dem=dem,pos_xyz=np.array([co[i][:3] for i in range(c.num_detectors)])).prep(); m.__class__=LT5; m=as11(m.prep5()); return cas(m,D,dict(blind=True),**k)
