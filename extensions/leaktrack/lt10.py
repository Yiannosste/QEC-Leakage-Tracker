"""Leak-tracking decoder with learning and raw-measurement side information (wrapper around lt10.cpp: the same decoder as lt6.py / lt9.cpp, faster when the model holds many weak error classes)."""
import ctypes, numpy as np
from lt2 import lib
from lt3 import LT3
class LT10(LT3):
    """a model whose mechanisms / pivots may look at one raw measured bit: ms[mechanism], ps[pivot] = measurement index or -1"""
    def prep5(s,ms=None,ps=None):
        s.ms=np.full(len(s.mech),-1,np.int32) if ms is None else np.asarray(ms,np.int32); s.ps=np.full(max(s.np,1),-1,np.int32) if ps is None else np.asarray(ps,np.int32); s.L5=lib('lt10'); return s
    def __getstate__(s): return {k:v for k,v in s.__dict__.items() if k not in('L','L3','L5')}
    def __setstate__(s,d): s.__dict__.update(d); s.L=None; s.L3=None; s.L5=lib('lt10')
    def run(s,dets,raw=None,K=1000,delta=1e-5,dcut=1e-4,la=3,alpha=.5,alpha2=1.,maxleak=8,lag=None,threads=1,mp=None,mp1=None,pB=None,pD=None,T=None,H=None,blind=False,learn=False,labels=None,evw=1.,labw=0.,occ=False,retry=True,prefix=False,flo=1.):
        """mp, mp1: rates when the side bit is 0 / 1. T: np x 2 x 2 x 2 (side bit, parity before, parity after) or np x 2 x 2"""
        syn=np.ascontiguousarray((dets if s.key is None else dets[:,s.key]).astype(np.uint8)); n=len(syn); llr=np.zeros(n); ev=np.zeros(n); wk=np.zeros(n)
        f=lambda x:np.ascontiguousarray(x,dtype=float); P=lambda x:x.ctypes.data_as(ctypes.c_void_p)
        m=f(s.mp if mp is None else mp); m1=f(m if mp1 is None else mp1); b=f(s.pB if pB is None else np.broadcast_to(pB,(s.nq,s.R))); b=f(b*0 if blind else np.where(s.pB>0,b,0)); d=f(s.pD if pD is None else np.broadcast_to(pD,(s.nq,s.R)))
        t=f(s.T if T is None else T); t=f(np.repeat(t[:,None],2,1)) if t.ndim==3 else t; h=None if H is None or blind else f(H); rw=None if raw is None else np.ascontiguousarray(raw.astype(np.uint8))
        I=s.ip3+[s.ms,s.ps]; ip=(ctypes.c_void_p*len(I))(*[P(x) for x in I]); dp=(ctypes.c_void_p*6)(P(m),P(b),P(d),P(t),None if h is None else P(h),P(m1)); dim=np.array([s.nd,len(s.mech),s.nq,s.R,s.F,s.W],np.int32)
        cnt=[np.zeros((len(s.mech),2)),np.zeros((s.nq,s.R)),np.zeros((s.nq,s.R)),np.zeros((s.nq,s.R)),np.zeros((max(s.np,1),2,2,2)),np.zeros((s.nq,s.nq,2))]; op=(ctypes.c_void_p*6)(*[P(x) for x in cnt]); oc=np.zeros((n,s.nq,s.R),np.float32) if occ else None
        lab=np.ascontiguousarray(labels.astype(np.uint8)) if labels is not None else np.zeros(n,np.uint8); pre=np.zeros((n,s.nd),np.float32) if prefix else None
        ci=np.array([K,la,maxleak,-1 if lag is None else lag],np.int32); cd=np.array([delta,alpha,alpha2,dcut,flo],float)
        s.L5.lt10(P(dim),ip,dp,P(ci),P(cd),n,P(syn),P(llr),P(ev),P(wk),int(learn),ctypes.c_double(evw),ctypes.c_double(labw),P(lab),op,P(oc) if occ else None,P(pre) if prefix else None,threads,None if rw is None else P(rw),0 if rw is None else rw.shape[1])
        dead=np.nonzero(ev<-1e299)[0]; nd_=len(dead)
        if nd_ and retry and not learn:
            l2,e2=s.run(dets[dead],raw=None if raw is None else raw[dead],K=max(5*K,2000),delta=1e-9,dcut=0,la=la,alpha=min(alpha,.3),alpha2=min(alpha2,.5),maxleak=maxleak,lag=lag,threads=threads,mp=mp,mp1=mp1,pB=pB,pD=pD,T=T,H=H,blind=blind,retry=False,flo=flo); llr[dead]=l2; ev[dead]=e2
        s.work=wk; s.dead=nd_; out=[llr,ev]
        if learn: out.append(dict(err=cnt[0],birth=cnt[1],stay=cnt[2],back=cnt[3],kick=cnt[4],hop=cnt[5],n=n-nd_))
        if occ: out.append(oc)
        if prefix: out.append(pre)
        return out

import copy
def as10(m): x=copy.copy(m); x.__class__=LT10; x.L5=lib('lt10'); return x
