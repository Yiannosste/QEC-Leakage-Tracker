"""speed against accuracy on Google 72Q validation shots, one core. One beam for every shot, guides look at most 2 rounds ahead (online). speed.py fit.pkl shots out.json"""
import sys,json,time; from gev import *
f,nv,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; n=os.path.basename(f)[:-4]; w=n.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); rs=[10,30,50]; pr,M=restore(S,p,b,fit,rs); X={r:data(S,p,b,r,20000,20000+nv) for r in rs}; res=[]
G={k:sum(int((pred(S,p,b,r,d,20000,20000+nv)!=X[r][1]).sum()) for r in rs) for k,d in DECS.items()}; print('Google',G,flush=True); m6={r:as6(M[r]) for r in rs}
for dc,K in ((1e-1,100),(3e-2,200),(1e-2,300),(3e-3,500),(1e-3,1000),(3e-4,1000),(1e-4,1000)):
    F=0; t=0; W=0
    for r in rs: D,O,Q=X[r]; t0=time.process_time(); l,e=m6[r].run(D,K=K,dcut=dc,delta=dc/10,flo=1e-3,la=1,lag=2,blind=mode!='leak',**pr.args(M[r],r)); t+=time.process_time()-t0; F+=int(((l>0)!=O).sum()); W+=m6[r].work.sum()
    res.append(dict(dcut=dc,K=K,failures=F,us_per_round=round(t/nv/sum(rs)*1e6,1),work_per_round=round(float(W)/nv/sum(rs)))); print(n,res[-1],flush=True)
json.dump(dict(fit=n,shots=nv,rounds=rs,google=G,res=res),open(out,'w'),indent=1)
