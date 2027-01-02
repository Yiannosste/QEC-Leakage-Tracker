"""Sycamore, validation shots 20000..24999 only: how much does a slower search bring?   CHIP=syc PATCH=.. SAMPLE=.. syc_beam.py basis model.pkl round shots cut,K[,floor] .."""
import sys,os; A=sys.argv[1:]; sys.argv=['x']
from pairx import *; import time; from lt11 import as11
S=os.environ['SAMPLE']; b,f,r,n=A[0],A[1],int(A[2]),int(A[3]); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fitof(S,b)); m,a=as11(M[r]),pv.args(M[r],r); D,O,_=data(S,P,b,r,20000,20000+n); O=np.asarray(O).ravel().astype(bool); y=np.where(O,1,-1); w0=None
for s in ['two levels']+A[4:]:
    t=time.process_time()
    if s=='two levels': u=[cas(m,D[i:i+500],a) for i in range(0,n,500)]
    else: q=[float(x) for x in s.split(',')]; u=[m.run(D[i:i+500],K=int(q[1]),dcut=q[0],delta=q[0]/10,flo=q[2] if len(q)>2 else 1e-3,**a)[:2] for i in range(0,n,500)]
    t=time.process_time()-t; l=np.concatenate([x[0] for x in u]); w=(l>0)!=O; L=np.logaddexp(0,-y*l)
    if w0 is None: w0,L0=w,L
    print(S,P,b,'r',r,'n',n,s,'| failures',w.sum(),'fixed',(w0&~w).sum(),'broken',(w&~w0).sum(),'| nll %.5f, change %.5f +- %.5f'%(L.mean(),(L-L0).mean(),(L-L0).std()/n**.5),'| ms per round %.2f'%(t/n/r*1e3),flush=True)
