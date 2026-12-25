"""Is the beam large enough at d=7? The same model with a third, ten times finer level. CHIP=wil PATCH=.. beam7.py basis round model.pkl shots"""
from pairx import *; from lt10 import as10
b,r,f,n=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]); S='wil'; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m,a=as10(M[r]),pv.args(M[r],r); D,O,_=data(S,P,b,r,20000,20000+n); O=O.ravel().astype(bool); R={}
for nm,lv in (('frozen',((1e-3,1000,3.),(1e-4,1000,0.))),('+1e-5 below 2',((1e-3,1000,3.),(1e-4,1000,2.),(1e-5,3000,0.))),('+1e-5 below 4, K 5000',((1e-3,1000,5.),(1e-4,2000,4.),(1e-5,5000,0.)))):
    t=time.process_time(); u=[cas(m,D[i:i+500],a,lv) for i in range(0,n,500)]; l,e=np.concatenate([x[0] for x in u]),np.concatenate([x[1] for x in u]); w=(l>0)!=O; R[nm]=(w,e,l); w0,e0,l0=R['frozen']
    print(b,'r',r,'%-24s failures %d (fixed %d broken %d) evidence %.4f (%+.4f) expected failures %.1f, %.0f us per round'%(nm,w.sum(),(w0&~w).sum(),(w&~w0).sum(),e.mean(),(e-e0).mean(),(1/(1+np.exp(np.abs(l)))).sum(),(time.process_time()-t)/n/r*1e6),flush=True)
