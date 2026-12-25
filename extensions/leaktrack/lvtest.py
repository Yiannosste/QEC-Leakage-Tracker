"""Which beam levels are needed? Same model, same validation shots (20000..), several settings, paired against the first one. lvtest.py sample basis model.pkl round shots 'levels;levels;..'   (levels: cut,K,threshold+cut,K,threshold ..)"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from lt10 import as10
S,b,f,r,n=A[0],A[1],A[2],int(A[3]),int(A[4]); fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m,a=as10(M[r]),pv.args(M[r],r); D,O,_=data(S,P,b,r,20000,20000+n); O=O.ravel().astype(bool); w0=None
for s in A[5].split(';'):
    lv=[(float(x),int(y),float(t)) for x,y,t in (u.split(',') for u in s.split('+'))]; t=time.process_time(); u=[cas(m,D[i:i+1000],a,levels=lv) for i in range(0,n,1000)]; t=time.process_time()-t; l=np.concatenate([x[0] for x in u]); e=np.concatenate([x[1] for x in u]); w=(l>0)!=O
    if w0 is None: w0,e0=w,e
    print(S,P,b,'r',r,'%-34s'%s,'failures %d of %d (fixed %d broken %d) evidence %+.3f, %.0f us per round'%(w.sum(),n,(w0&~w).sum(),(w&~w0).sum(),(e-e0).mean(),t/n/r*1e6),flush=True)
