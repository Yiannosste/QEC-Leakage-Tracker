"""Do leaks start together with an ordinary fault somewhere else? For every shot: posterior chance that qubit q starts to leak in round r (backward pass)
times posterior chance of every fault within 3 rounds, summed over shots and rounds. Compared with shots drawn from the learned model, where births are independent of the faults.
birthpair.py fit.pkl rounds first last out.pkl [sim]"""
import sys,os; os.environ['SIDE']='0'
from gev import *; from fsamp import fsample
f,r,a0,a1,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; sim=len(sys.argv)>6
w=os.path.basename(f)[:-4].split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m0=M[r]; m=as6(m0); a=pr.args(m0,r)
D=fsample(m0,a,a1-a0,np.random.default_rng(a0+11),True)[0] if sim else data(S,p,b,r,a0,a1)[0]
t=time.time(); nm=len(m0.mech); tz=np.round(m0.xyz[:,2]-m0.xyz[:,2].min()).astype(int); mr=np.array([tz[list(x[0])].min() if len(x[0]) else 0 for x in m0.mech]); cls=pr.ix[r]; nc=len(pr.p); nq=m0.nq; J=np.zeros((nq,7,nc)); BB=np.zeros((nq,m0.R)); E0=np.zeros(nc)
for s in range(len(D)):
    l,e,c=m.run(D[s:s+1],K=1000,dcut=1e-3,delta=1e-4,flo=1e-3,learn=True,**a)[:3]; pm=c['err'].sum(1); B=c['birth']; BB+=B; j=np.nonzero(pm>.003)[0]; np.add.at(E0,cls[j],pm[j]); qs,rs=np.nonzero(B>.02)
    for q,rr in zip(qs,rs):
        if rr<4 or rr>r-4: continue
        d=mr[j]-rr; k=np.abs(d)<=3; np.add.at(J[q],(d[k]+3,cls[j[k]]),pm[j[k]]*B[q,rr])
pickle.dump(dict(J=J,B=BB,E=E0,n=len(D)),open(out,'wb')); print('model' if sim else 'real',len(D),'shots %.0f s'%(time.time()-t),'births per shot %.3f'%(BB.sum()/len(D)),flush=True)
