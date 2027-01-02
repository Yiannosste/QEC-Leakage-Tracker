"""draws error histories (which faults, which leaks) from the posterior of the leak decoder"""
import ctypes,numpy as np; from lt2 import lib
def histories(s,dets,a,ns=8,mode=0,labels=None,K=1000,dcut=3e-4,delta=3e-5,la=3,alpha=.5,maxleak=8,mf=96,threads=1):
    """s: packed LT5 model, a: its arguments. mode 0: from P(errors | detections); 1: also given the true logical bit; 2: given the wrong one. Returns (ids [shots, ns, mf] with -1 = empty, llr, log evidence). ids >= number of mechanisms are leak births"""
    L=lib('lt5s'); syn=np.ascontiguousarray((dets if s.key is None else dets[:,s.key]).astype(np.uint8)); n=len(syn); llr=np.zeros(n); ev=np.zeros(n); wk=np.zeros(n); f=lambda x:np.ascontiguousarray(x,dtype=float); P=lambda x:x.ctypes.data_as(ctypes.c_void_p)
    m=f(a['mp']); m1=f(a.get('mp1') if a.get('mp1') is not None else m); b=f(np.where(s.pB>0,np.broadcast_to(a['pB'],(s.nq,s.R)),0)); d=f(np.broadcast_to(a['pD'],(s.nq,s.R))); t=f(a['T']); t=f(np.repeat(t[:,None],2,1)) if t.ndim==3 else t; h=None if a.get('H') is None else f(a['H'])
    I=s.ip3+[s.ms,s.ps]; ip=(ctypes.c_void_p*len(I))(*[P(x) for x in I]); dp=(ctypes.c_void_p*6)(P(m),P(b),P(d),P(t),None if h is None else P(h),P(m1)); dim=np.array([s.nd,len(s.mech),s.nq,s.R,s.F,s.W],np.int32)
    cnt=[np.zeros((len(s.mech),2)),np.zeros((s.nq,s.R)),np.zeros((s.nq,s.R)),np.zeros((s.nq,s.R)),np.zeros((max(s.np,1),2,2,2)),np.zeros((s.nq,s.nq,2))]; op=(ctypes.c_void_p*6)(*[P(x) for x in cnt]); lab=np.ascontiguousarray(labels.astype(np.uint8)) if labels is not None else np.zeros(n,np.uint8); ids=np.full((n,ns,mf),-1,np.int32)
    ci=np.array([K,la,maxleak,-1],np.int32); cd=np.array([delta,alpha,1.,dcut],float)
    L.lt5s(P(dim),ip,dp,P(ci),P(cd),n,P(syn),P(llr),P(ev),P(wk),1,ctypes.c_double(1.),ctypes.c_double(0.),P(lab),op,None,None,threads,None,0,ns,mf,mode,P(ids)); return ids,llr,ev
