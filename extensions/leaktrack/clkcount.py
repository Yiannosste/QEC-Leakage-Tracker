"""How often does every error happen in every round? One backward sweep of the learned model over real shots, counts kept per mechanism (= class and round). No labels.
clkcount.py sample basis model.pkl round lo hi out.npz [clock.pkl]"""
import sys; A=sys.argv[1:]; sys.argv=['x']
from pairx import *
S,b,f,r,lo,hi,out=A[0],A[1],A[2],int(A[3]),int(A[4]),int(A[5]),A[6]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,isx=loadany(S,b,[r],z,fit); m=M[r]; a=pv.args(m,r)
if len(A)>7: import clock; clock.apply(a,m,pickle.load(open(A[7],'rb')))
D,O,_=data(S,P,b,r,lo,hi); C=np.zeros(len(m.mech)); n=0; ev=0.; t0=time.time()
for i in range(0,len(D),250):
    l,e,c=m.run(D[i:i+250],K=1000,dcut=1e-4,delta=1e-5,learn=True,blind=False,**a)[:3]; ok=e>-1e299; n+=int(ok.sum()); ev+=float(e[ok].sum()); C+=c['err'].sum(1)
t=np.array([int(m.xyz[list(d),2].min()) for d,o,p in m.mech]); np.savez(out,C=C,n=n,ev=ev/n,mp=a['mp'],ix=pv.o.ix[r],t=t,o=np.array([o for d,o,p in m.mech])); pickle.dump(list(m.ck),open(out.replace('.npz','.ck'),'wb')); print(S,b,'r',r,'shots',n,'evidence %.4f'%(ev/n),'faults per round: counted %.4f, model %.4f'%(C.sum()/n/r,a['mp'].sum()/r),'%.0f s'%(time.time()-t0),flush=True)
