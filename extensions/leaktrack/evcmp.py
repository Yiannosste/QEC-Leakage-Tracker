from berlin import *
P=sys.argv[1]; cl=classes(P)
for T,n in ((10,400),(20,300),(50,120)):
    e0=None
    for f in sys.argv[2:]:
        z=pickle.load(open(f,'rb')); m=model(P,T,cl,z.get('extra',{}),z['q']); pr=Par({T:m}).load(z); D,O=shots(P,T,'val'); ix=np.linspace(0,len(D)-1,n).astype(int); l,e=decode(m,pr.args(m),D[ix],False,levels=[(1e-4,2000,0)]); e0=e if e0 is None else e0; d=e-e0
        print(T,f,'ev %.3f'%e.mean(),'diff %.3f +- %.3f'%(d.mean(),d.std()/n**.5),'fails',int(((l>0)!=O[ix]).sum()),flush=True)
