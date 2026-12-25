"""cascade decode with the balanced beam: every shot gets a coarse beam, only doubtful shots get finer ones"""
import copy,numpy as np; from lt2 import lib; from lt6 import LT6
LEVELS=[(1e-3,1000,3.),(1e-4,1000,1.),(1e-5,3000,0.)] # (dcut, K, go to the next level when |LLR| is below this)
def as6(m):
    if m.__class__.__name__=="LT7": return m
    x=copy.copy(m); x.__class__=LT6; x.L5=lib('lt9'); return x
def cascade(m6,D,raw,a,blind,levels=LEVELS,flo=1e-3,threads=1):
    n=len(D); l=np.zeros(n); e=np.zeros(n); k=np.arange(n); used=[]
    for dc,K,t in levels:
        if not len(k): break
        x,y=m6.run(D[k],raw=None if raw is None else raw[k],K=K,dcut=dc,delta=dc/10,flo=flo,blind=blind,threads=threads,**a); l[k]=x; e[k]=y; used.append(len(k)); k=k[np.abs(x)<t]
    return l,e,used
