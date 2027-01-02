"""same shots, same model, old engine against new engine. lt10test.py sample basis model.pkl round shots"""
import sys; from pairx import *; from lt10 import as10; from cascade import *
S,b,f,r,n=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]); fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,isx=loadany(S,b,[r],z,fit); D,O,_=data(S,P,b,r,20000,20000+n); O=O.ravel().astype(bool); a=pv.args(M[r],r); R={}
for nm,m in (('lt9',as6(M[r])),('lt10',as10(M[r]))):
    for lv,(dc,t) in (('1e-3',(1e-3,3.)),('1e-4',(1e-4,0.))):
        t=time.process_time(); w=time.time(); l,e=m.run(D,K=1000,dcut=dc,delta=dc/10,flo=1e-3,**a)[:2]; t=time.process_time()-t; R[nm,lv]=(l,e); print(nm,lv,'failures',int(((l>0)!=O).sum()),'evidence %.4f'%e.mean(),'cpu %.0f us per round'%(t/n/r*1e6),'work %.0f states x classes per round'%(m.work.mean()/r),flush=True)
for lv in ('1e-3','1e-4'): x,y=R['lt9',lv],R['lt10',lv]; print(lv,'decisions changed',int(((x[0]>0)!=(y[0]>0)).sum()),'log odds difference: median %.1e max %.1e'%(np.median(np.abs(x[0]-y[0])),np.abs(x[0]-y[0]).max()),'evidence difference mean %.1e'%(y[1]-x[1]).mean())
