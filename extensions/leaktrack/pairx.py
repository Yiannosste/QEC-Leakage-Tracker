"""Adds the pairs of faults that come together (found by cooc.py from sampled error histories) to the noise model.
rates(tag, b, zmin): {(pattern, observable): rate per round}; loadX: the final model + these classes."""
import os,sys
CHIP=os.environ.get('CHIP','72')
if CHIP=='wil': _a=sys.argv; sys.argv=['x']; import wilpipe,fastmodel; fastmodel.on(); sys.argv=_a   # must come first, it redirects the data and the folders
import vg,absent
from absent import *
from pairs import extend5
import glob
if 'PATCH' in os.environ: P=os.environ['PATCH']; vg.P=absent.P=P
def fitof(S,b):
    f=f'wfit/{S}_{P}_{b}_leak_free.pkl' if CHIP=='wil' else f'gfit/{S}_{P}_{b}_leak_ev.pkl'; return pickle.load(open(f if os.path.exists(f) else f.replace('_free','_stage1'),'rb'))
def table(tag,b,what='real'):
    A={}; sr=0
    for f in sorted(glob.glob(f'cooc/{tag}_{b}_{what}_r*.npz')):
        z=np.load(f); names=pickle.load(open(f.replace('.npz','.names'),'rb')); C,E,n,rd=z['C'],z['E'],int(z['n']),int(z['rounds']); sr+=n*rd
        for i,j,d in zip(*np.nonzero((E>0)|(C>0))):
            s=set(names[i][0])
            for (x,y,t) in names[j][0]: s^={(x,y,t+int(d))}
            if not s: continue
            l=min(t for _,_,t in s); k=tuple(sorted((x,y,t-l) for x,y,t in s)); o=names[i][1]^names[j][1]; u=A.setdefault(k,{}).setdefault(o,[0.,0.]); u[0]+=C[i,j,d]*n; u[1]+=E[i,j,d]*n
    return A,sr
def rates(tag,b,zmin,cache={}):
    """rate and z come from both bases together, the observable from basis b"""
    if tag not in cache: cache[tag]={x:table(tag,x) for x in 'XZ'}
    (A,sa),(B,sb)=cache[tag][b],cache[tag]['Z' if b=='X' else 'X']; out={}
    for k,v in A.items():
        c=sum(x[0] for x in v.values()); e=sum(x[1] for x in v.values()); w=B.get(k,{}); c2=sum(x[0] for x in w.values()); e2=sum(x[1] for x in w.values()); n=sa+(sb if w else 0); rate=(c+c2-e-e2)/n; zz=(c+c2-e-e2)/np.sqrt(e+e2+1)
        if zz<zmin or rate<=0: continue
        o=max(v,key=lambda q:v[q][0]-v[q][1]); out[k,o]=(rate,zz)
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
def loadany(S,b,rs,z,fit):
    """a model file with or without found pairs, all rates as learned. Returns (parameters, {round: model}, mask of the pair classes)"""
    if 'cl' not in z: pv,M,_c=loadA(S,b,rs,z,fit,z.get('kind','old')); return pv,M,np.zeros(len(pv.o.p),bool)
    pv,M,_c,isx=loadX(S,b,rs,z,fit,z['cl'],1.,1.); pr=pv.o; ic={k:i for i,k in enumerate(z['ci'])}
    for k,i in pr.ci.items():
        if k in ic: pr.p[i]=z['p'][ic[k]]
        else: assert not isx[i],k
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
