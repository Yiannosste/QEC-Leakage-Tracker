"""Whiteness test of a model with gate leaks: at every detector, the chance that it fires given everything before it, and what it did.
innova.py sample basis model.pkl rounds first last out.npz [sim]   (sim: shots drawn from the model itself)"""
from absent import *; from fsamp2 import fsample2
S,b,f,r,a0,a1,out=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; sim=len(sys.argv)>8; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb'))
if f=='base': pv,M=restore(S,P,b,fit,[r])
else: z=pickle.load(open(f,'rb')); pv,M=loadA(S,b,[r],z,fit,z.get('kind','old'))[:2]
m0=M[r]; m=as6(m0); a=pv.args(m0,r); D,O=fsample2(m0,a,a1-a0,np.random.default_rng(a0+7)) if sim else data(S,P,b,r,a0,a1)[:2]
t=time.time(); res=m.run(D,K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,la=1,prefix=True,**a); l,e,pre=res[0],res[1],res[2]
X=D[:,m0.key].astype(np.float32); pre=np.concatenate([np.zeros((len(D),1)),np.asarray(pre,float)],1); q=np.exp(np.minimum(np.diff(pre,axis=1),0)); Q=np.where(X>0,q,1-q)
np.savez(out,X=X.astype(np.uint8),P=Q.astype(np.float32),xyz=m0.xyz,l=l,o=O,e=e); print('model' if sim else 'real',len(D),'shots %.0f s, failures'%(time.time()-t),((l>0)!=O).sum(),'evidence %.3f'%e.mean(),flush=True)
