"""Whiteness test of the decoder's own predictions (as for a Kalman filter in radar tracking).
The sweep gives P(detector i fires | all earlier detectors). If the learned noise model is right, the prediction errors
e_i = x_i - P_i are uncorrelated with everything before them. innov.py fit.pkl rounds first last out.npz [sim]
sim: the same number of shots drawn from the learned model instead of the chip, as the control"""
import sys,os; os.environ['SIDE']='0'
from gev import *; from fsamp import fsample
f,r,a0,a1,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; sim=len(sys.argv)>6
w=os.path.basename(f)[:-4].split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m0=M[r]; m=as6(m0); a=pr.args(m0,r)
if sim: D,O=fsample(m0,a,a1-a0,np.random.default_rng(a0+7),mode=='leak')
else: D,O,_=data(S,p,b,r,a0,a1)
t=time.time(); res=m.run(D,K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,la=1,prefix=True,blind=mode!='leak',**a); l,e,pre=res[0],res[1],res[2]
X=D[:,m0.key].astype(np.float32); pre=np.concatenate([np.zeros((len(D),1)),np.asarray(pre,float)],1); d=np.diff(pre,axis=1); q=np.exp(np.minimum(d,0)); P=np.where(X>0,q,1-q)
np.savez(out,X=X.astype(np.uint8),P=P.astype(np.float32),xyz=m0.xyz,l=l,o=O,e=e); print('%s %d shots in %.0f s, failures %d'%('model' if sim else 'real',len(D),time.time()-t,((l>0)!=O).sum()),'| mean detection %.5f, mean prediction %.5f'%(X.mean(),P.mean()),'| last prefix = evidence',float(np.abs(pre[:,-1]-e).max()),flush=True)
