"""Adds the pairs of faults that come together (found by cooc.py from sampled error histories) to the noise model.
rates(tag, b, zmin): {(pattern, observable): rate per round}; loadX: the final model + these classes."""
import os,sys
CHIP=os.environ.get('CHIP','72')
if CHIP=='wil': _a=sys.argv; sys.argv=['x']; import wilpipe,fastmodel; fastmodel.on(); sys.argv=_a   # must come first, it redirects the data and the folders
if CHIP=='syc': _a=sys.argv; sys.argv=['x']; import sycpipe,fastmodel; fastmodel.on(); sys.argv=_a
import vg,absent
from absent import *
from pairs import extend5
import glob
if 'PATCH' in os.environ: P=os.environ['PATCH']; vg.P=absent.P=P
def fitof(S,b):
    f=f'sfit/{S}_{P}_{b}_leak_free.pkl' if CHIP=='syc' else f'wfit/{S}_{P}_{b}_leak_free.pkl' if CHIP=='wil' else f'gfit/{S}_{P}_{b}_leak_ev.pkl'; return pickle.load(open(f if os.path.exists(f) else f.replace('_free','_stage1'),'rb'))
def table(tag,b,what='real'):
    """counts C and expected counts E of every pair (i, j, lag), added up over the files. Same model in all files, so the same names"""
    C=E=names=None; sr=0
    for f in sorted(glob.glob(f'cooc/{tag}_{b}_{what}_r*.npz')):
        z=np.load(f); nm=pickle.load(open(f.replace('.npz','.names'),'rb')); n,rd=int(z['n']),int(z['rounds']); sr+=n*rd
        if names is None: names=nm; C=z['C']*n; E=z['E']*n
        else: assert nm==names; C+=z['C']*n; E+=z['E']*n
    i,j,d=np.nonzero((E>0)|(C>0)); return names,i.astype(np.int32),j.astype(np.int32),d.astype(np.int8),C[i,j,d],E[i,j,d],sr
def _mix(x): x=x*np.uint64(0x9E3779B97F4A7C15); x^=x>>np.uint64(31); x=x*np.uint64(0xBF58476D1CE4E5B9); return x^(x>>np.uint64(29))
def merged(names,i,j,d):
    """a 64-bit fingerprint of the merged pattern of every pair (moved so that it starts in round 0; 0 = nothing left) and its observable"""
    T=max(t for k,o in names for _,_,t in k)+2; co=sorted({(x,y) for k,o in names for x,y,_ in k}); h={c:np.uint64(int.from_bytes(__import__('hashlib').blake2b(repr(c).encode(),digest_size=8).digest(),'little')) for c in co}
    H=np.zeros((len(names),T),np.uint64)
    for q,(k,o) in enumerate(names):
        for x,y,t in k: H[q,t]^=h[x,y]
    S=H[i]; one=d==1; S[one,1:]^=H[j[one],:-1]; S[~one]^=H[j[~one]]; lead=np.argmax(S!=0,1); key=np.zeros(len(i),np.uint64); ix=np.arange(len(i))
    with np.errstate(over='ignore'):
        for t in range(T): q=lead+t; v=np.where(q<T,S[ix,np.minimum(q,T-1)],np.uint64(0)); key=_mix(key^v)+np.uint64(t+1)
    key[(S==0).all(1)]=0; ob=np.array([o for k,o in names]); return key,(ob[i]^ob[j]).astype(np.int64)
def pattern(names,i,j,d):
    s=set(names[i][0])
    for (x,y,t) in names[j][0]: s^={(x,y,t+int(d))}
    l=min(t for _,_,t in s); return tuple(sorted((x,y,t-l) for x,y,t in s))
def rates(tag,b,zmin,cache={}):
    """rate and z come from both bases together, the observable from basis b"""
    if tag not in cache:
        cache[tag]={}
        for x in 'XZ': nm,i,j,d,c,e,sr=table(tag,x); k,o=merged(nm,i,j,d); g=k!=0; cache[tag][x]=(nm,i[g],j[g],d[g],c[g],e[g],sr,k[g],o[g])
    nm,i,j,d,c,e,sa,k,o=cache[tag][b]; B=cache[tag]['Z' if b=='X' else 'X']; u,inv=np.unique(k,return_inverse=True); cs=np.bincount(inv,weights=c); es=np.bincount(inv,weights=e)
    ub,ib=np.unique(B[7],return_inverse=True); cb=np.bincount(ib,weights=B[4]); eb=np.bincount(ib,weights=B[5]); q=np.searchsorted(ub,u); q[q==len(ub)]=0; hit=ub[q]==u; c2=np.where(hit,cb[q],0.); e2=np.where(hit,eb[q],0.); n=sa+np.where(hit,B[6],0)
    rate=(cs+c2-es-e2)/n; zz=(cs+c2-es-e2)/np.sqrt(es+e2+1); good=np.nonzero((zz>=zmin)&(rate>0))[0]; out={}; order=np.argsort(inv,kind='stable'); st=np.searchsorted(inv[order],good); en=np.searchsorted(inv[order],good,side='right')
    for g,x,y in zip(good,st,en):
        r=order[x:y]; ex={}
        for w in r: ex[o[w]]=ex.get(o[w],0.)+c[w]-e[w]
        w=r[0]; out[pattern(nm,i[w],j[w],d[w]),int(max(ex,key=ex.get))]=(float(rate[g]),float(zz[g]))
    return out
def cands(m,cl):
    X=np.round(m.xyz[:,:3],2); ix={(float(x),float(y),int(t)):i for i,(x,y,t) in enumerate(X)}; T0,T1=int(X[:,2].min()),int(X[:,2].max()); have={(tuple(D),o) for D,o,p in m.mech}; r=[]
    for (k,o) in cl:
        for t in range(T0,T1+1):
            D=[ix.get((float(x),float(y),t+dt)) for x,y,dt in k]
            if any(d is None for d in D): continue
            D=tuple(sorted(D))
            if (D,o) in have: continue
            r.append((D,o))
    return r
def loadX(S,b,rs,z,fit,cl,scale=1.,thin=1.):
    """cl: {(pattern, o): (rate, z)}"""
    import gev; keep=gev.restore; base={}
    def rest(S_,P_,b_,f_,rs_):
        old,M0=keep(S_,P_,b_,f_,rs_)
        for r in rs_: base[r]=len(M0[r].mech); M0[r]=extend5(M0[r],cands(M0[r],cl))
        return old,M0
    g=setupA.__globals__; g0=g['restore']; g['restore']=rest
    try: pv,M,c=loadA(S,b,rs,z,fit,z.get('kind','old'))
    finally: g['restore']=g0
    pr=pv.o; n=0; isx=np.zeros(len(pr.p),bool)
    for (k,o),(rate,_z) in cl.items():
        q=('x',o,tuple(sorted((float(x),float(y),int(t)) for x,y,t in k)))
        if q in pr.ci: pr.p[pr.ci[q]]=min(rate*scale,.05); isx[pr.ci[q]]=True; n+=1
    if thin!=1: pr.p[~isx]*=thin
    return pv,M,c,isx
def loadany0(S,b,rs,z,fit):
    """a model file with or without found pairs, all rates as learned. Returns (parameters, {round: model}, mask of the pair classes)"""
    if 'cl' not in z: pv,M,_c=loadA(S,b,rs,z,fit,z.get('kind','old')); return pv,M,np.zeros(len(pv.o.p),bool)
    pv,M,_c,isx=loadX(S,b,rs,z,fit,z['cl'],1.,1.); pr=pv.o; ic={k:i for i,k in enumerate(z['ci'])}
    for k,i in pr.ci.items():
        if k in ic: pr.p[i]=z['p'][ic[k]]
        else: assert not isx[i],k
    return pv,M,isx
def loadany(S,b,rs,z,fit):
    """loadany0 plus the clock, if the model file has one (rates that depend on the round number)"""
    pv,M,isx=loadany0(S,b,rs,z,fit)
    if z.get('clock'): import clock; clock.wrap(pv,z['clock'])
    return pv,M,isx
if __name__=='__main__':
    from scipy.stats import binomtest
    S,tag,b,f,r,lo,hi=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]); t0=time.time(); fit=fitof(S,b); z=pickle.load(open(f,'rb')); D,O,_=data(S,P,b,r,lo,hi); O=O.ravel().astype(bool)
    def dec(pv,M):
        m,a=as6(M[r]),pv.args(M[r],r); q=[cas(m,D[i:i+1000],a) for i in range(0,len(D),1000)]; return np.concatenate([x[0] for x in q]),np.concatenate([x[1] for x in q])
    pv,M,_c=loadA(S,b,[r],z,fit,z.get('kind','old')); l0,e0=dec(pv,M); f0=(l0>0)!=O; print(S,b,'r',r,'shots',len(D),'| final model: failures',f0.sum(),'evidence %.4f'%e0.mean(),'%.0f s'%(time.time()-t0),flush=True)
    for spec in sys.argv[8:]:
        zm,sc,th=[float(x) for x in spec.split(',')]; cl=rates(tag,b,zm); t1=time.time(); pv,M,_c,isx=loadX(S,b,[r],z,fit,cl,sc,th); l,e=dec(pv,M); f1=(l>0)!=O; x,y=int((f0&~f1).sum()),int((f1&~f0).sum()); np.savez(f'cooc/val_{tag}_{b}_r{r}_{spec}.npz',l=l,e=e,l0=l0,e0=e0,O=O)
        print('  z > %g, rates x %g, single faults x %g: classes %d, extra events per round %.4f, mechanisms %d -> failures %d (fixed %d broken %d, p %.3f), evidence change %+.4f +- %.4f, %.0f s'%(zm,sc,th,isx.sum(),sum(v[0] for v in cl.values())*sc,len(M[r].mech),f1.sum(),x,y,binomtest(x,max(x+y,1)).pvalue,(e-e0).mean(),(e-e0).std()/len(e)**.5,time.time()-t1),flush=True)
