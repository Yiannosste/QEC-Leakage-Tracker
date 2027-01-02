"""Does every shot need the fine level? Fine level (cut 1e-4) on all validation shots against the frozen two-level search of evx2.py / wvalg.py (cached), for every threshold in between. Engine lt11.
CHIP=wil PATCH=.. allfine.py sample basis round,round model.pkl"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from lt11 import as11
S,b,rs,f=A[0],A[1],[int(x) for x in A[2].split(',')],A[3]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); nm=os.path.basename(f)[:-4]
for r in rs:
    q=f'innov/val/{S}_{b}_{nm}_r{r}_5000.npz'; o=q.replace('.npz','_fine.npz'); c=np.load(q); D,O,_=data(S,P,b,r,20000,25000); O=O.ravel().astype(bool); assert (((c['l']>0)!=O)==c['w']).all()
    if not os.path.exists(o):
        pv,M,_x=loadany(S,b,[r],z,fit); m,a=as11(M[r]),pv.args(M[r],r); t=time.process_time(); u=[m.run(D[i:i+500],K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,**a)[:2] for i in range(0,5000,500)]; t=time.process_time()-t; l,e=np.concatenate([x[0] for x in u]),np.concatenate([x[1] for x in u]); np.savez(o,l=l,e=e,w=(l>0)!=O,t=t)
    y=np.load(o); cl,yl=c['l'],y['l']; T=[3,4,5,6,8,10,15,1e9]; v=[int((np.where(np.abs(cl)<t,yl,cl)>0).__ne__(O).sum()) for t in T]
    print(P,b,'r',r,'two levels %d | fine on all %d (fixed %d, broken %d), %.0f us per round | with threshold'%(c['w'].sum(),y['w'].sum(),(c['w']&~y['w']).sum(),(y['w']&~c['w']).sum(),float(y['t'])/5000/r*1e6),dict(zip(T,v)),'| share of shots below it',[round(float((np.abs(cl)<t).mean()),3) for t in T[:-1]],flush=True)
