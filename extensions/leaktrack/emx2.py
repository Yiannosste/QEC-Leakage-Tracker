"""EM on a model after adding the pairs of faults that a counting run (cooc2.py) found. No labels, shots 0..19999. Works again and again: the start file may already hold pairs.
emx2.py sample tag basis in.pkl out.pkl rounds zmin scale thin steps shots_per_file eta [trim: drop pair classes below this rate at the end]"""
from pairx import *
S,tag,b,start,out,rs,zm,sc,th,its,nb,eta=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],[int(x) for x in sys.argv[6].split(',')],float(sys.argv[7]),float(sys.argv[8]),float(sys.argv[9]),int(sys.argv[10]),int(sys.argv[11]),float(sys.argv[12]); TR=float(sys.argv[13]) if len(sys.argv)>13 else 0.
log=lambda *a:print(*a,flush=True); t0=time.time(); fit=fitof(S,b); z=pickle.load(open(start,'rb')); old=dict(z.get('cl',{})); new={k:v for k,v in rates(tag,b,zm).items() if k not in old}; cl={**old,**new}
pv,M,_c,isx=loadX(S,b,rs,z,fit,cl,sc,th); pr=pv.o; ic={k:i for i,k in enumerate(z['ci'])}
if old:
    for k,i in pr.ci.items():
        if isx[i] and k in ic: pr.p[i]=z['p'][ic[k]]
log('pair classes before %d, new %d, in the model %d, set up in %.0f s'%(len(old),len(new),int(isx.sum()),time.time()-t0)); tr={r:data(S,P,b,r,0,20000) for r in rs}
r=rs[-1]; w=np.bincount(pr.ix[r],minlength=len(pr.p)); rng=np.random.default_rng(3); pr.S=None; kw=dict(K=1000,dcut=1e-4,delta=1e-5)
if hasattr(pv,'Sh'): del pv.Sh
def save(it):
    q=pack(pv,z['ev'],rs); q['kind']=z.get('kind','old'); q['cl']=cl; q['isx']=isx; q['it']=it
    if TR and it==its-1: # the weak classes go, so the decoder stays fast
        low={k for k,i in pr.ci.items() if isx[i] and pr.p[i].max()<TR}; q['cl']={(k,o):v for (k,o),v in cl.items() if ('x',o,tuple(sorted((float(x),float(y),int(t)) for x,y,t in k))) not in low}; q['dropped']=len(low); log('dropped %d pair classes below %g'%(len(low),TR))
    pickle.dump(q,open(out,'wb'))
for it in range(its):
    o={k:getattr(pr,k).copy() for k in ('p','b0','b','d','t')}; h0=pv.h.copy(); A,e=estep(pv,M,tr,rng,nb,kw); g=1. if it==0 else max((it+1)**-.7,.15); mstep(pv,A,g)
    if eta!=1:
        for k,cc in (('p',(1e-7,.45)),('b0',(1e-6,.3)),('b',(1e-6,.1)),('d',(1e-3,.9)),('t',(.005,.995))): setattr(pr,k,mix(o[k],getattr(pr,k),eta,cc))
        pv.h=mix(h0,pv.h,eta,(1e-4,.98))
    pr.d[pv.nu:]=1.; fixF(pr); log('%2d evidence %.3f | pair events per round %.4f, all other faults %.4f | pair classes above 1e-4: %d, above 1e-5: %d | %.0f s'%(it,e,(w*pr.p[:,0])[isx].sum()/r,(w*pr.p[:,0])[~isx].sum()/r,int((pr.p[isx,0]>1e-4).sum()),int((pr.p[isx,0]>1e-5).sum()),time.time()-t0)); save(it)
