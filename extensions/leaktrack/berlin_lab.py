"""last learning stage with labels. berlin_lab.py patch in.pkl out.pkl [options]"""
from berlin import *
P,start,out=sys.argv[1:4]; o=dict(x.split('=') for x in sys.argv[4:]); g=lambda k,d:type(d)(o[k]) if k in o else d; t0=time.time()
Ts=[int(x) for x in o.get('Ts','5,10,20,30,50').split(',')]; leak=g('leak',1)>0; thr=g('thr',1); nv=g('nv',2500); z=pickle.load(open(start,'rb')); cl=classes(P); q=z['q']; ex=dict(z.get('extra',{})); tm=g('trim',1e-5); n0=len(ex); ex={k:v for k,v in ex.items() if z['p'][z['ci'].get(('x',)+k,0)]>=tm} if ex else ex; print('found classes',n0,'kept',len(ex))
if g('twin',.05): # every bulk error gets a twin with the other logical bit: same detectors, only labels can tell how often it comes
    R={}
    for (k,i) in z['ci'].items():
        if k[0]==('b',0) or k[0]=='x': R[k[1],k[2]]=max(R.get((k[1],k[2]),0),z['p'][i])
    for (sh,ob),p in R.items():
        if (sh,1-ob) not in R: ex[sh,1-ob]=p*g('twin',.05)
M={T:model(P,T,cl,ex,q) for T in Ts}; pr=Par(M).load(z); tr={T:shots(P,T,'train') for T in Ts}; va={T:shots(P,T,'val') for T in Ts}
if len(z.get('ci'))<len(pr.ci): print('classes',len(z['ci']),'->',len(pr.ci))
def val(n,tag):
    f={}; L=0
    for T in Ts:
        D,O=va[T]; ix=np.linspace(0,len(D)-1,min(n,len(D))).astype(int); l,e=decode(M[T],pr.args(M[T]),D[ix],not leak,levels=[(g('dc',1e-3),1000,0)],thr=thr); f[T]=int(((l>0)!=O[ix]).sum()); L+=float(np.logaddexp(0,-np.where(O[ix],1,-1)*l).mean())
    print('  ',tag,'val fails',f,sum(f.values()),'nll %.4f'%(L/len(Ts)),'%.0f s'%(time.time()-t0),flush=True)
def save(i=0): pickle.dump(dict(pr.state(),sup=z['sup'],q=q,extra=ex,opt=o),open(out,'wb'))
val(nv,'start'); nb=dict(zip(Ts,[int(x) for x in o.get('nb','300,250,150,50,10').split(',')]))
adam(pr,M,tr,g('steps',400),nb,lr=g('lr',.05),evw=g('evw',.02),dcut=g('dc',1e-3),leak=leak,thr=thr,every=g('every',50),seed=g('seed',1),call=lambda i:(val(nv,'avg'),save()))
save(); val(20000,'FULL')
