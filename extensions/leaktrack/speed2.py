"""Speed against accuracy of the final models, one core. (CHIP=wil PATCH=.. for Willow)
speed2.py mode sample rounds,rounds shots out.json X=model.pkl Z=model.pkl
mode fail: failures on the validation shots 20000.. next to Google's decoders (any machine load is fine)
mode time: CPU time per round and shot on the first shots (run it on an idle machine). Both modes write into the same out.json"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from lt11 import as11 as as10; import json,fcntl
mode,S,rs,n,out=A[0],A[1],[int(x) for x in A[2].split(',')],int(A[3]),A[4]; mods=dict(x.split('=') for x in A[5:])
ON=[(3e-2,200),(1e-2,300),(3e-3,500),(1e-3,1000),(3e-4,1000),(1e-4,1000)]; OFF={'offline, two levels':((1e-3,1000,3.),(1e-4,1000,0.)),'offline, quick level only':((1e-3,1000,0.),)}
def google(b,r):
    if CHIP=='wil': return {k:wilpipe.pred(S,P,b,r,d,20000,20000+n) for k,d in wilpipe.ev72.DECS.items()}
    import gev; return {k:gev.pred(S,P,b,r,d,20000,20000+n) for k,d in gev.DECS.items()}
def put(k,v):
    with open(out+'.lock','w') as L: fcntl.flock(L,fcntl.LOCK_EX); J=json.load(open(out)) if os.path.exists(out) else {}; J.setdefault(mode,{})[k]=v; json.dump(J,open(out,'w'),indent=1)
for b,f in mods.items():
    fit=fitof(S,b); z=pickle.load(open(f,'rb'))
    for r in rs:
        pv,M,_x=loadany(S,b,[r],z,fit); m,a=as10(M[r]),pv.args(M[r],r); D,O,_=data(S,P,b,r,20000,20000+n); O=O.ravel().astype(bool); m.run(D[:20],K=100,dcut=1e-2,delta=1e-3,flo=1e-3,**a)
        if mode=='fail': [put(f'{P} {b} {r} Google {k}',int((v!=O).sum())) for k,v in google(b,r).items()]; put(f'{P} {b} {r} shots',n)
        run={f'online, cut {c:g}, K {K}':(lambda c=c,K=K:np.concatenate([m.run(D[i:i+500],K=K,dcut=c,delta=c/10,flo=1e-3,la=1,lag=1,**a)[0] for i in range(0,n,500)])) for c,K in ON}
        run|={k:(lambda lv=lv:np.concatenate([cas(m,D[i:i+500],a,levels=lv)[0] for i in range(0,n,500)])) for k,lv in OFF.items()}
        for k,g in run.items(): t=time.process_time(); l=g(); t=(time.process_time()-t)/n/r*1e6; v=int(((l>0)!=O).sum()) if mode=='fail' else round(t,1); put(f'{P} {b} {r} {k}',v); print(P,b,r,k,v,'(%.0f us per round)'%t,flush=True)
