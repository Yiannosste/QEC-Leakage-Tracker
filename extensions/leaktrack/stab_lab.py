"""learning with the labels of the train shots. stab_lab.py group in.pkl out.pkl [options]"""
from stab import *
g_,start,out=sys.argv[1:4]; o=dict(x.split('=') for x in sys.argv[4:]); g=lambda k,d:type(d)(o[k]) if k in o else d
Ts=setg(g_); thr=g('thr',4); leak=g('leak',1)>0; nv=g('nv',2000); dc=g('dc',1e-3); t0=time.time(); z=pickle.load(open(start,'rb')) if start!='dem' else dict(ci={},ki={},p=[],t=[],b=[],q=Q); cl=classes(P); q=dict(z['q'],hook=g('hook',z['q'].get('hook',0))); ex=z.get('extra',{}); M={T:model(P,T,cl,ex,q) for T in Ts}; pr=par(M,{k:v for k,v in z.items()} if g('keep',1) else dict(z,ki={},b=[],d=[])); tr={T:shots(P,T,'train') for T in Ts}
if leak and not g('keep',1): pr.b[:]=g('b',1e-3); pr.b0={T:v*0+g('b0',5e-3) for T,v in pr.b0.items()}; pr.d[:]=g('d',.05)
def val(tag,n=nv,lv=[(1e-3,1000,0.)]):
    f,ev,L=fails(M,pr,'val',n,leak,levels=lv,thr=thr); print('  ',tag,'val',f,sum(f.values()),'nll',L,'%.4f'%np.mean(list(L.values())),'%.0f s'%(time.time()-t0),flush=True)
def save(): pickle.dump(dict(pr.state(),sup=set(),q=q,extra=ex,opt=o),open(out,'wb'))
val('start'); nb={T:int(x) for T,x in zip(Ts,o.get('nb','300,300,250,120,60' if g_=='base' else '250,60').split(','))}
adam(pr,M,tr,g('steps',400),nb,lr=g('lr',.05),evw=g('evw',.02),dcut=dc,leak=leak,thr=thr,every=g('every',50),seed=g('seed',1),eps=g('eps',.3),call=lambda i:(val('avg'),save()))
save(); val('end',lv=SV)
if g('full',0): val('FULL',20000,SV)
