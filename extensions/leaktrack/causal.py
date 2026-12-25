"""How far ahead does the online version really look? Random changes of the detections from round t0+L on must not change anything the sweep does up to round t0.
Compares the running evidence after every detector of the rounds <= t0. causal.py fit.pkl [shots]"""
import sys; from gev import *
f=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 40; w=os.path.basename(f)[:-4].split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b=w[6]; r=30; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=as6(M[r]); a=pr.args(M[r],r)
D,O,_=data(S,p,b,r,20000,20000+n); t=np.zeros(m.nd); t[:]=m.xyz[:,2]; t=np.round(t-t.min()).astype(int); inv=np.argsort(m.key); rng=np.random.default_rng(3); T0=12
print('rounds of the detectors, in sweep order',t[:3],t[-3:],'sorted',bool((np.diff(t)>=0).all()))
for la,lag in ((3,None),(1,4),(1,2),(1,1),(1,0),(0,2),(0,1),(0,0)):
    kw=dict(K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,la=la,lag=lag,prefix=True,**a); base=m.run(D,**kw)[2]; res=[]
    for L in range(0,9):
        X=D[:,m.key].copy(); s=t>=T0+L+1; X[:,s]^=(rng.random((n,int(s.sum())))<.3).astype(X.dtype); q=m.run(X[:,inv],**kw)[2]; d=np.abs(q-base)[:,t<=T0].max(1); res.append(int((d>1e-4).sum()))
    print('la',la,'lag',lag,'| shots whose sweep up to round t changes when the rounds after t+L change, L=0..8:',res,flush=True)
