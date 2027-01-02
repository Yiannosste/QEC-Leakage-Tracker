"""learning pass: old engine (lt5) against new engine (lt10), same shots, same model"""
import sys; from pairx import *; from lt10 import as10
S,b,f,r,n=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,isx=loadany(S,b,[r],z,fit); D,O,_=data(S,P,b,r,0,n); a=pv.args(M[r],r); kw=dict(K=1000,dcut=1e-4,delta=1e-5,learn=True); R=[]
for nm,m in (('lt5',M[r]),('lt10',as10(M[r]))):
    t=time.process_time(); q=m.run(D,**kw,**a); t=time.process_time()-t; R.append(q); print(nm,'cpu %.0f us per round'%(t/n/r*1e6),'evidence %.4f'%q[1].mean(),{k:(round(float(np.sum(v)),3) if not np.isscalar(v) else v) for k,v in q[2].items()},flush=True)
for k in R[0][2]:
    x,y=np.ravel(R[0][2][k]).astype(float),np.ravel(R[1][2][k]).astype(float)
    if x.size>1: print(k,'largest difference %.2e'%np.abs(x-y).max(),'of',round(x.max(),2),'| sum of differences %.2e of %.2f'%(np.abs(x-y).sum(),x.sum()))
