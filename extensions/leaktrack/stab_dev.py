"""label-free EM on one group. stab_dev.py group leak|blind out.pkl [options]"""
from stab import *
g_,mode,out=sys.argv[1:4]; o=dict(x.split('=') for x in sys.argv[4:]); g=lambda k,d:type(d)(o[k]) if k in o else d
Ts=setg(g_); Ts=[int(x) for x in o['Ts'].split(',')] if 'Ts' in o else Ts; nit=g('nit',12); nb=g('nb',200); nv=g('nv',2000); thr=g('thr',4); dc=g('dc',1e-3); leak=mode!='blind'; t0=time.time(); cl=classes(P); z0=pickle.load(open(o['init'],'rb')) if 'init' in o else {}
q=dict(Q,hook=g('hook',0)); ex=z0.get('extra',{}); M={T:model(P,T,cl,ex,q) for T in Ts}; m=M[Ts[-1]]; print('T',Ts[-1],'classes',len(cl),'mech',len(m.mech),'F',m.F,'width',m.width,round(m.mean_width,1),'free logical',m.free_logical,'%.0f s'%(time.time()-t0),flush=True)
pr=Par(M); rng=np.random.default_rng(0); tr={T:shots(P,T,'train') for T in Ts}
if z0: pr.load(z0)
def val(tag): f,ev,L=fails(M,pr,'val',nv,leak,thr=thr); print(tag,'val',f,sum(f.values()),'of',nv,'x',len(Ts),'ev',ev,'nll',L,'%.0f s'%(time.time()-t0),flush=True)
if g('v0',0): val('start')
for it in range(nit):
    w={T:max(40,int(nb*20/T)) for T in Ts}; A,ev,dead,nll,n=estep(pr,M,tr,rng,w,leak,dict(K=g('K',1000),dcut=dc,delta=dc/10),thr); mstep(pr,A,(it+1)**-.6 if it else 1.,leak)
    if it%3==2 or it==nit-1: print(it,'ev %.3f nll %.4f dead %d'%(ev,nll,dead),'%.0f s'%(time.time()-t0),flush=True)
val('end'); pickle.dump(dict(pr.state(),sup=set(),q=q,extra=ex),open(out,'wb'))
if leak:
    anc,xt,data,nb_=geo(P); nm=[f'd{x}' for x in data]+[f'a{x}{"X" if i in xt else "Z"}' for i,x in enumerate(anc)]; f=pr.b/(pr.b+pr.d); print('leaked at the start:',{T:round(float(v.sum()),3) for T,v in pr.b0.items()}); print('leaked share:',' '.join(f'{nm[i]}:{f[i]:.3f}(b{pr.b[i]:.4f},d{pr.d[i]:.3f})' for i in np.argsort(-f)))
