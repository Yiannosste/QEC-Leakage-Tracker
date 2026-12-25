"""Online version on Google 72Q validation shots: the guides may look only a few rounds ahead, one beam for every shot, so the decoder can run while the experiment runs.
online2.py fit.pkl shots out.json"""
import sys,json,time,pickle; from gev import *
f,nv,out=sys.argv[1],int(sys.argv[2]),sys.argv[3]; n=os.path.basename(f)[:-4]; w=n.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); rs=[10,30,50]; pr,M=restore(S,p,b,fit,rs); res={}
for name,kw,lv in (('offline, two levels',{},[(1e-3,1000,3.),(1e-4,1000,0.)]),('offline, one beam',{},[(1e-4,1000,0.)]),('online, 6 rounds ahead',dict(la=1,lag=4),[(1e-4,1000,0.)]),('online, 4 rounds ahead',dict(la=1,lag=2),[(1e-4,1000,0.)]),('online, 3 rounds ahead',dict(la=1,lag=1),[(1e-4,1000,0.)]),('online, 3 rounds ahead but not for leaks',dict(la=1,lag=0),[(1e-4,1000,0.)])):
    F={}; t=time.time(); G=0
    for r in rs:
        D,O,Q=data(S,p,b,r,20000,20000+nv); l,e,u=cascade(as6(M[r]),D,Q if pr.side else None,dict(pr.args(M[r],r),**kw),mode!='leak',levels=lv,flo=1e-3); F[r]=int(((l>0)!=O).sum()); G+=min(int((pred(S,p,b,r,d,20000,20000+nv)!=O).sum()) for d in DECS.values())
    res[name]=dict(fails=F,total=sum(F.values()),us_per_round=round((time.time()-t)/nv/sum(rs)*1e6)); print(n,name,res[name],'best Google per round count, summed',G,flush=True)
json.dump(dict(fit=n,shots=nv,rounds=rs,res=res),open(out,'w'),indent=1)
