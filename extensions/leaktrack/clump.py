"""Rare local clumps: count detections in a space-time window (checks within a distance of a data qubit, some rounds in a row), real shots against shots drawn from the learned model. clump.py sample basis rounds shots mode"""
import sys; from gev import *; from fsamp2 import fsample2
S,b,r,n,mode=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; P='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_{mode}_ev.pkl','rb')); pr,M=restore(S,P,b,fit,[r]); m=M[r]; a=pr.args(m,r); D,O=fsample2(m,a,n,np.random.default_rng(100+r)); X,Y,_=data(S,P,b,r,0,min(n,25000))
xyz=m.xyz; t=np.round(xyz[:,2]-xyz[:,2].min()).astype(int); pos=[(int(round(q[0])),int(round(q[1]))) for q in xyz]; u=sorted(set(pos)); ix={k:i for i,k in enumerate(u)}; T=t.max()+1
def cube(D): E=np.zeros((len(D),T,len(u)),np.int16); E[:,t,[ix[p] for p in pos]]=D[:,m.key]; return E
A,B=cube(X),cube(D); up=np.array(u,float); cx=np.arange(up[:,0].min(),up[:,0].max()+1); cy=np.arange(up[:,1].min(),up[:,1].max()+1); print(S,b,'r',r,'real',len(A),'model',len(B),'shots, detections real %.4f model %.4f'%(X.mean(),D.mean()))
for rad,dt in ((1.1,1),(1.1,2),(1.1,3),(2.3,1),(2.3,2),(2.3,3),(3.2,2),(3.2,4)):
    W=np.array([[np.hypot(p[0]-x,p[1]-y)<=rad for p in up] for x in cx for y in cy if (int(x)+int(y))%2==0],np.int16).T; W=W[:,W.sum(0)>=(4 if rad<2 else 5 if rad<3 else 8)]; H=[]
    for E in (A,B):
        N=(E[:,2:T-1].reshape(-1,len(u)).astype(np.float32)@W.astype(np.float32)).reshape(len(E),T-3,-1); c=np.cumsum(np.concatenate([np.zeros_like(N[:,:1]),N],1),1); N=(c[:,dt:]-c[:,:-dt]).astype(int); H.append(np.bincount(N.ravel(),minlength=40)[:40]/N.size)
    ra,rb=[h[::-1].cumsum()[::-1] for h in H]; se=np.sqrt(ra*(1-ra)/(len(A)*3)+1e-30); print('radius',rad,'rounds',dt,'windows',W.shape[1],'| P(N>=k) real/model:',' '.join('%d:%.1e(%.2f)'%(k,ra[k],ra[k]/rb[k]) for k in range(1,20) if ra[k]>2e-6 and rb[k]>0))
