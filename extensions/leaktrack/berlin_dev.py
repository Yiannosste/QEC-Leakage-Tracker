from berlin import *
P,mode=sys.argv[1],sys.argv[2]; o=dict(x.split('=') for x in sys.argv[3:]); g=lambda k,d:type(d)(o[k]) if k in o else d
Ts=[int(x) for x in o.get('Ts','5,10,20,30,50').split(',')]; nit=g('nit',12); nb=g('nb',200); nv=g('nv',2000); thr=g('thr',1); dc=g('dc',1e-3); leak=mode!='blind'; t0=time.time()
cl=classes(P); sup,bad=support(P,cl); print(P,mode,'classes',len(cl),'logical support',sorted(sup),'bad X checks',bad,flush=True)
q=dict(sup=sup,hook=g('hook',0)); z0=pickle.load(open(o['init'],'rb')) if 'init' in o else {}; ex=z0.get('extra',{}); M={T:model(P,T,cl,ex,q) for T in Ts}; m=M[Ts[-1]]; print('T',Ts[-1],'mech',len(m.mech),'F',m.F,'W',m.W,'width',m.width,round(m.mean_width,1),'sweep',m.sw,'free logical',m.free_logical,'%.0f s'%(time.time()-t0),flush=True)
pr=Par(M); rng=np.random.default_rng(0); tr={T:shots(P,T,'train') for T in Ts}; va={T:shots(P,T,'val') for T in Ts}; kw=dict(K=g('K',1000),dcut=dc,delta=dc/10)
if 'init' in o: pr.load(z0)
if 'b' in o and not ex: pr.b[:]=g('b',1e-3); pr.b0={T:v*0+g('b0',.02) for T,v in pr.b0.items()}; pr.d[:]=g('d',.05); pr.t[:]=.5
def val(n,tag):
    f={}; ev={}
    for T in Ts: D,O=va[T]; l,e=decode(M[T],pr.args(M[T]),D[:n],not leak,thr=thr); f[T]=int(((l>0)!=O[:n]).sum()); ev[T]=round(float(np.maximum(e,-1e3).mean()),3)
    print(tag,'val fails',f,sum(f.values()),'of',n,'x',len(Ts),'| evidence',ev,'%.0f s'%(time.time()-t0),flush=True); return f
for it in range(nit):
    w={T:max(20,int(nb*20/T)) for T in Ts}; A,ev,dead,nll,n=estep(pr,M,tr,rng,w,leak,kw,thr); mstep(pr,A,(it+1)**-.6 if it else 1.,leak)
    if it%3==2 or it==nit-1: print(it,'ev %.3f nll %.4f dead %d'%(ev,nll,dead),'%.0f s'%(time.time()-t0),flush=True)
    if (it+1)%g('ve',100)==0: val(nv,f'it {it+1}')
val(nv,'end'); pickle.dump(dict(pr.state(),sup=sup,q=q,extra=ex),open(o.get('out',f'berlin/{P}_{mode}.pkl'),'wb'))
if leak:
    anc,xt,data,nb_=geo(P); nm=[f'd{x}' for x in data]+[f'a{x}{"X" if i in xt else "Z"}' for i,x in enumerate(anc)]; f=pr.b/(pr.b+pr.d); print("leaked at the start:",{T:round(float(v.sum()),3) for T,v in pr.b0.items()}); print('leaked share:',' '.join(f'{nm[i]}:{f[i]:.3f}(b{pr.b[i]:.4f},d{pr.d[i]:.3f})' for i in np.argsort(-f)[:14]))
