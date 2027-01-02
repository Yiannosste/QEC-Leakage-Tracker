"""Does the noise drift from shot to shot? Detection counts per check and per shot, autocorrelation along the shot number. drift.py sample basis rounds"""
import sys,os; os.environ['SIDE']='0'
from gev import *
S,b,r=sys.argv[1],sys.argv[2],int(sys.argv[3]); p='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{p}_{b}_leak_ev.pkl','rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]
D,O,Q=data(S,p,b,r,0,25000); X=D[:,m.key].astype(np.float32); xyz=np.round(m.xyz,2); loc=sorted({tuple(v) for v in xyz[:,:2]}); C=np.stack([X[:,(xyz[:,:2]==l).all(1)].sum(1) for l in loc],1); n=len(C)
print(S,b,r,'shots',n,'checks',len(loc),'mean detections per shot %.2f var/mean %.2f'%(C.sum(1).mean(),C.sum(1).var()/C.sum(1).mean()))
Zt=(C-C.mean(0))/C.std(0); tot=(C.sum(1)-C.sum(1).mean())/C.sum(1).std()
def ac(z,L): return (z[:-L]*z[L:]).mean(0)
Ls=[1,2,3,5,10,20,50,100,200,500,1000,2000,5000]
print('noise floor of one number %.4f'%(1/np.sqrt(n)))
print('all checks together, lag in shots:',{L:round(float(ac(tot,L)),4) for L in Ls})
print('single checks, mean over checks:',{L:round(float(ac(Zt,L).mean()),4) for L in Ls},'floor %.4f'%(1/np.sqrt(n*len(loc))))
A=np.stack([ac(Zt,L) for L in (1,2,3,4,5,6,7,8,9,10)]).mean(0); o=np.argsort(-A); print('checks with the longest memory (mean of lag 1..10):',[(tuple(float(v) for v in loc[i]),round(float(A[i]),4)) for i in o[:8]])
for B in (100,500,2500):
    k=n//B; Y=C[:k*B].reshape(k,B,-1).mean(1); chi=Y.var(0,ddof=1)/(C.var(0)/B); i=np.argsort(-chi)[:5]; tt=C.sum(1)[:k*B].reshape(k,B).mean(1); print('blocks of %d: variance of block means over the value for independent shots, mean over checks %.3f +- %.3f, worst'%(B,chi.mean(),np.sqrt(2/(k-1)/len(loc))),[(tuple(float(v) for v in loc[j]),round(float(chi[j]),2)) for j in i],'| total %.2f'%(tt.var(ddof=1)/(C.sum(1).var()/B)))
f=O.astype(float); print('initial/label column mean',f.mean(),'autocorrelation of the label lag 1',round(float(((f[:-1]-f.mean())*(f[1:]-f.mean())).mean()/f.var()),4))
