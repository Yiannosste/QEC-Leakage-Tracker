"""The noise changes from file to file. Start from the joint model and learn again on one file only, without labels.
perfile.py sample basis rounds in.pkl out.pkl passes_steps shots_per_step eta"""
from absent import *
from scipy.stats import binomtest
S,b,r,start,out,its,nb,eta=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5],int(sys.argv[6]),int(sys.argv[7]),float(sys.argv[8]); log=lambda *a:print(*a,flush=True); t0=time.time()
fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(start,'rb')); pv,M,cl=loadA(S,b,[r],z,fit,z.get('kind','old')); m0=as6(M[r]); a0=pv.args(M[r],r); a0={k:(v.copy() if hasattr(v,'copy') else v) for k,v in a0.items()}
D,O,_=data(S,P,b,r,20000,25000); m,a=as6(M[r]),a0; res={}
def dec(a):
    l=[];e=[]
    for i in range(0,len(D),1000): x,y=cas(m,D[i:i+1000],a); l.append(x); e.append(y)
    return np.concatenate(l),np.concatenate(e)
l0,e0=dec(a0); f0=(l0>0)!=O.ravel().astype(bool); log(S,b,r,'joint model: failures',int(f0.sum()),'evidence %.4f'%e0.mean(),'%.0f s'%(time.time()-t0)); tr=data(S,P,b,r,0,20000); pr=pv.o; perm=np.random.default_rng(5).permutation(20000); pr.S=None
if hasattr(pv,'Sh'): del pv.Sh
kw=dict(K=1000,dcut=3e-4,delta=3e-5)
for it in range(its):
    ix=perm[(it*nb)%20000:(it*nb)%20000+nb]; sub={r:tuple(x[ix] if x is not None and hasattr(x,'__len__') else x for x in tr)}; o={k:getattr(pr,k).copy() for k in ('p','b0','b','d','t')}; h0=pv.h.copy(); A,e=estep(pv,M,sub,np.random.default_rng(it),nb,kw); g=1. if it==0 else (it+1)**-.8; mstep(pv,A,g)
    if eta!=1:
        for k,c in (('p',(1e-6,.45)),('b0',(1e-6,.3)),('b',(1e-6,.1)),('d',(1e-3,.9)),('t',(.005,.995))): setattr(pr,k,mix(o[k],getattr(pr,k),eta,c))
        pv.h=mix(h0,pv.h,eta,(1e-4,.98))
    pr.d[pv.nu:]=1.; fixF(pr); log('  step',it,'training evidence %.4f'%e,'%.0f s'%(time.time()-t0))
    if it==its-1 or it==its//2-1:
        q=pack(pv,z['ev'],[r]); q['kind']=z.get('kind','old'); pickle.dump(q,open(out,'wb')); l1,e1=dec(pv.args(M[r],r)); f1=(l1>0)!=O.ravel().astype(bool); x,y=int((f0&~f1).sum()),int((f1&~f0).sum()); log(S,b,r,'own model after',it+1,'steps: failures',int(f1.sum()),'against',int(f0.sum()),'fixed',x,'broken',y,'p %.3f'%binomtest(x,max(x+y,1)).pvalue,'evidence change %+.4f +- %.4f'%((e1-e0).mean(),(e1-e0).std()/len(e0)**.5),'%.0f s'%(time.time()-t0)); np.savez(out.replace('.pkl','.npz'),l0=l0,e0=e0,l1=l1,e1=e1,O=O)
