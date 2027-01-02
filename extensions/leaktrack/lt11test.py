"""same shots, same model, engine lt10 against lt11: the sums must agree. (CHIP=wil PATCH=.. for Willow) lt11test.py sample basis model.pkl round shots"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from lt10 import as10; from lt11 import as11
S,b,f,r,n=A[0],A[1],A[2],int(A[3]),int(A[4]); fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); D,O,_=data(S,P,b,r,20000,20000+n); O=O.ravel().astype(bool); a=pv.args(M[r],r)
for nm,kw in (('offline 1e-2',dict(K=300,dcut=1e-2,delta=1e-3)),('offline 1e-3',dict(K=1000,dcut=1e-3,delta=1e-4)),('offline 1e-4',dict(K=1000,dcut=1e-4,delta=1e-5)),('online 1e-3',dict(K=1000,dcut=1e-3,delta=1e-4,la=1,lag=1)),('online 1e-4',dict(K=1000,dcut=1e-4,delta=1e-5,la=1,lag=1))):
    R={}
    for e,m in (('lt10',as10(M[r])),('lt11',as11(M[r]))): m.run(D[:4],flo=1e-3,**kw,**a); t=time.process_time(); l,v=m.run(D,flo=1e-3,**kw,**a)[:2]; R[e]=(l,v,(time.process_time()-t)/n/r*1e6)
    x,y=R['lt10'],R['lt11']; print(S,P,b,r,'%-13s lt10 %.0f us, lt11 %.0f us per round (%.2f times faster) | decisions changed %d of %d | log odds difference median %.1e max %.1e | evidence difference mean %.1e max %.1e'%(nm,x[2],y[2],x[2]/y[2],((x[0]>0)!=(y[0]>0)).sum(),n,np.median(np.abs(x[0]-y[0])),np.abs(x[0]-y[0]).max(),(y[1]-x[1]).mean(),np.abs(x[1]-y[1]).max()),flush=True)
