"""How far ahead does the online version look, with leaks born in gates and the kick basis for absent qubits? Same test as causal.py. causalA.py sample basis model.pkl [shots]"""
from absent import *
S,b,f=sys.argv[1],sys.argv[2],sys.argv[3]; n=int(sys.argv[4]) if len(sys.argv)>4 else 40; r=30; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(f,'rb')); pv,M,_c=loadA(S,b,[r],z,fit,z.get('kind','old')); m,a=as6(M[r]),pv.args(M[r],r)
D,O,_=data(S,P,b,r,20000,20000+n); t=np.zeros(m.nd); t[:]=m.xyz[:,2]; t=np.round(t-t.min()).astype(int); inv=np.argsort(m.key); rng=np.random.default_rng(3); T0=12; print('rounds of the detectors in sweep order sorted',bool((np.diff(t)>=0).all()))
for la,lag in ((1,2),(1,1),(1,0)):
    kw=dict(K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,la=la,lag=lag,prefix=True,**a); base=m.run(D,**kw)[2]; res=[]
    for L in range(0,7):
        X=D[:,m.key].copy(); s=t>=T0+L+1; X[:,s]^=(rng.random((n,int(s.sum())))<.3).astype(X.dtype); q=m.run(X[:,inv],**kw)[2]; d=np.abs(q-base)[:,t<=T0].max(1); res.append(int((d>1e-4).sum()))
    print('la',la,'lag',lag,'| shots of',n,'whose sweep up to round t changes when the rounds after t+L change, L=0..6:',res,flush=True)
