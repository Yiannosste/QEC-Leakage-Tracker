"""All learning steps for one group of ibm_boston or ibm_miami (ibm2.py). Resumes: every finished stage is a file.
ibm2_run.py group outdir stage[,stage..] [options key=value]
stages: v1 (EM, leaks), blind (EM, no leaks), s (search for missing error pairs), v3 (EM again with them), bs / b3 (the same two without leaks), lab / labblind (last stage with labels), val (scores the validation shots)
w=cal learns from the whole first half (final models), w=train leaves the validation quarter out."""
import sys,time; from ibm2 import *; import ibm2; from psample import histories; from multiprocessing import Pool
g_,out,stages=sys.argv[1:4]; o=dict(x.split('=') for x in sys.argv[4:]); opt=lambda k,d:type(d)(o[k]) if k in o else d
thr=opt('thr',1); w_=opt('w','train'); big='_d7_' in g_; RS=[r for r in rounds(g_) if r>=1]; BINS=tuple(int(x) for x in o.get('bins','').split('+') if x); os.makedirs(out,exist_ok=True); F=lambda s:f'{out}/{g_}_{s}.pkl'; t0=time.time()
def say(*a): print(g_,*a,'%.0f s'%(time.time()-t0),flush=True)
def load(f): return pickle.load(open(f,'rb'))
def dump(d,f):
    with open(f+'.tmp','wb') as h: pickle.dump(d,h)
    os.replace(f+'.tmp',f)
def models(ex): return {r:as11(model2(g_,r,ex,BINS)) for r in RS}
def em(stage,leak,init=None,nit=opt('nit',12),nb=opt('nb',200)):
    if os.path.exists(F(stage)): return
    z0=load(init) if init else {}; ex=z0.get('extra',{}); M=models(ex); pr=Par(M); tr={r:data_of(g_,r,w_) for r in RS}; rng=np.random.default_rng(0)
    if z0: pr.load(z0)
    dc=opt('dc',3e-3 if big else 1e-3)
    for it in range(nit):
        A,ev,dead,nll,n=estep(pr,M,tr,rng,{r:min(1000,max(40,int(nb*20/r))) for r in RS},leak,dict(K=1000,dcut=dc,delta=dc/10,flo=FLO(g_)),thr); mstep(pr,A,(it+1)**-.6 if it else 1.,leak)
        if it%4==3: say(stage,it,'ev %.3f nll %.4f dead %d'%(ev,nll,dead))
    dump(dict(pr.state(),extra=ex,bins=BINS,leak=leak),F(stage))
def _hist(a):
    r,lo,hi=a; m=MM[r]; X=data_of(g_,r,w_)[0]; ix=np.random.default_rng(5).permutation(len(X))[lo:hi]; ar=PR.args(m)
    if not LEAK: ar['pB']=ar['pB']*0
    c0,t,nc=INFO[r]; ids,l,e=histories(m,X[ix],ar,NS,0,None,mf=600,dcut=1e-3,delta=1e-4); C=np.zeros((nc,nc,LAG+1),np.float32); Fq=np.zeros(nc); nm=len(m.mech)
    for i in range(len(ix)):
        for k in range(NS):
            q=ids[i,k]; q=q[(q>=0)&(q<nm)]; q=q[c0[q]>=0]; a_=c0[q]; b=t[q]; np.add.at(Fq,a_,1); d=b[None,:]-b[:,None]; x,y=np.nonzero((d>=0)&(d<=LAG)); keep=(x!=y)&((d[x,y]>0)|(a_[x]<a_[y])); np.add.at(C,(a_[x[keep]],a_[y[keep]],d[x[keep],y[keep]]),1)
    nz=np.nonzero(C); return nz,C[nz]/NS,Fq/NS,len(ix)
def find(stage,init,leak):
    """draw error histories from the decoder's own sum and join errors that come together more often than chance, as berlin_find.py"""
    global MM,PR,INFO,NS,LAG,LEAK
    if os.path.exists(F(stage)): return
    z=load(init); ex=dict(z['extra']); MM=models(ex); PR=Par(MM).load(z); NS,LAG,LEAK=4,2,leak; per=2 if g_.startswith('bos') else 1; names={}; INFO={}; Ts=[r for r in RS if r>=8]
    for r in Ts:
        m=MM[r]; top=int(m.lab[:,2].max()); c0=np.full(len(m.mech),-1); t=np.zeros(len(m.mech),int)
        for i,(k,(D,ob,_)) in enumerate(zip(m.ck,m.mech)):
            l=min(int(m.lab[x,2]) for x in D); t[i]=l; sh=tuple(sorted((round(float(m.lab[x,0]),2),round(float(m.lab[x,1]),2),int(m.lab[x,2])-l) for x in D))
            if 3<=l<=top-4: c0[i]=names.setdefault((sh,ob,l%per),len(names))
        INFO[r]=(c0,t)
    nc=len(names); nm=list(names); C=np.zeros((nc,nc,LAG+1)); E=np.zeros_like(C); RR=np.zeros(per); INFO={r:(a,b,nc) for r,(a,b) in INFO.items()}; N=opt('nh',3000); jobs=[(r,i,i+100) for r in Ts for i in range(0,min(N,len(data_of(g_,r,w_)[0])),100)]
    with Pool(thr) as p:
        for (r,_,_),(nz,v,f,n) in zip(jobs,p.imap(_hist,jobs)):
            C[nz]+=v; c0,t,_=INFO[r]; top=int(MM[r].lab[:,2].max()); mp=PR.p[PR.ix[r]]; R=np.zeros((nc,top+1)); k=c0>=0; np.add.at(R,(c0[k],t[k]),mp[k])
            for d in range(LAG+1): e=R[:,:top+1-d]@R[:,d:].T; E[:,:,d]+=n*(e if d else np.triu(e,1))
            for a in range(per): RR[a]+=n*sum(1 for l in range(3,top-3) if l%per==a)
    acc={}
    for a,b,d in zip(*np.nonzero((C>0)|(E>1e-3))):
        sa,oa,pa=nm[a]; s=set(sa)^{(x,y,t+int(d)) for x,y,t in nm[b][0]}
        if not s: continue
        l=min(t for _,_,t in s); k=(tuple(sorted((x,y,t-l) for x,y,t in s)),(pa+l)%per); v=acc.setdefault(k,[0,0,0,0]); ob=oa^nm[b][1]; v[ob]+=C[a,b,d]; v[2+ob]+=E[a,b,d]
    new={}
    for (sh,pa),(c0,c1,e0,e1) in acc.items():
        c,e=c0+c1,e0+e1; zz=(c-e)/np.sqrt(e+1); ob=int(c1-e1>c0-e0)
        if zz<opt('z',3.) or len(sh)>12 or (sh,ob,pa) in names or (sh,ob,pa) in ex: continue
        new[sh,ob,pa]=max((c-e)/RR[pa],1e-6)
    say(stage,'bulk classes',nc,'close pairs drawn / expected',np.round(C.sum((0,1))/E.sum((0,1)),3),'new classes',len(new),'rate per round %.4f'%sum(new.values())); top_=sorted(new.items(),key=lambda x:-x[1])[:opt('max',1500)]
    ex.update(dict(top_)); dump(dict(z,extra=ex),F(stage))
def lab(stage,init,leak):
    if os.path.exists(F(stage)): return
    z=load(init); ex={k:v for k,v in z['extra'].items() if max([z['p'][i] for c,i in z['ci'].items() if c[0]=='x' and c[1:4]==k] or [0])>=1e-5}; M=models(ex); pr=Par(M).load(z); tr={r:data_of(g_,r,w_) for r in RS}; nb={r:int(min(300,max(10,opt('nbl',1500)/r))) for r in RS}
    adam(pr,M,tr,opt('steps',300),nb,lr=opt('lr',.05),evw=opt('evw',.02),dcut=opt('dcl',1e-3),leak=leak,thr=thr,every=100,log=lambda *a,**k:say(stage,*a),eps=opt('eps',.3)); dump(dict(pr.state(),extra=ex,bins=BINS,leak=leak,opt=o),F(stage))
INIT=dict(s='v1',v3='s',bs='blind',b3='bs',lab=opt('from','v3'),labblind=opt('from','b3'))
for s in stages.split(','):
    if s in('v1','blind'): em(s,s=='v1')
    elif s in('v3','b3'): em(s,s=='v3',F(INIT[s]))
    elif s=='v3t':   # only the strongest found pairs (top=200)
        if not os.path.exists(F('v3t')): z=load(F('s')); n=len(load(F('v1'))['extra']); z['extra']=dict(list(z['extra'].items())[:n+opt('top',200)]); dump(z,F('st')); em('v3t',True,F('st'))
    elif s in('s','bs'): find(s,F(INIT[s]),s=='s')
    elif s.startswith('lab'): lab(s,F(INIT['labblind' if s.startswith('labblind') else 'lab']),not s.startswith('labblind'))
    elif s.startswith(('val','fine')):   # fine: the same shots with a third, finer beam for the doubtful ones
        fine=s.startswith('fine'); tag='fine' if fine else 'val'; lv=LV[:1]+[(1e-4,1000,1.5),(1e-5,4000,0.)] if fine else LV
        for v in s.split(':')[1].split('+'):
            if not os.path.exists(F(v)) or os.path.exists(f'{out}/{tag}_{g_}_{v}.npz'): continue
            z=load(F(v)); M=models(z['extra']); pr=Par(M).load(z); a={}; f,ev,nll,n=fails2(g_,M,pr,'val',z['leak'],levels=lv,thr=thr,out=a); np.savez_compressed(f'{out}/{tag}_{g_}_{v}.npz',**a); say(tag.upper(),v,sum(f.values()),'of',n,f,'ev %.3f nll %.4f'%(ev,nll))
