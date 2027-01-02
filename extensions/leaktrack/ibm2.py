"""ibm_boston and ibm_miami: model of the leak decoder straight from the Stim circuits, for memory and stability runs, any distance. Learning and decoding come from berlin.py.
A group = one code layout, one basis, one day. It has one noise model, shared by all its states and round counts.
Shots of every setting, in file order: first half = learning (its last quarter = validation), second half = test. Only ibm2_test.py opens the test half.
IBM_ROOT holds boston/ (unpacked converted sets) and miami/converted/."""
import os,glob,json,gzip,hashlib
from berlin import *
import stim; from lt2 import dem_mechs,kick_vectors; from boston import geometry
ROOT=os.environ.get('IBM_ROOT','/home/user/data'); CACHE=os.environ.get('IBM_CACHE','ibmcache'); EDGE2=3; ALLOW_TEST=False
def groups():
    """{name: {rounds: [folders]}}"""
    G={}
    for s in ('2026-06-01_memory_patches_d3_d5','2026-06-19_memory_patches_d5','2026-05-02_memory_d7','2026-06-01_memory_d7','2026-06-19_memory_d7'):
        for p in sorted(os.listdir(f'{ROOT}/boston/{s}')) if os.path.isdir(f'{ROOT}/boston/{s}') else ():
            q=p.replace('qiskit_ckts_d_7_','d7_').replace('_fewer_rounds_results_0','').replace('memory_dynamic_2_7_',''); 
            for b,st in (('Z',('0','1')),('X',('plus','minus'))):
                for x in st:
                    for r in sorted(os.listdir(f'{ROOT}/boston/{s}/{p}/state_{x}')): G.setdefault(f'bos{s[5:7]}{s[8:10]}_{q}_{b}',{}).setdefault(int(r[1:]),[]).append(f'{ROOT}/boston/{s}/{p}/state_{x}/{r}')
    for f in sorted(glob.glob(f'{ROOT}/miami/converted/fig*/*')):
        fig,e=f.split('/')[-2:]
        if 'nodefect_capped' in e: continue   # the same shots as nodefect_uniform
        for x in ('_ket0','_ket1','_ketplus','_ketminus'): e=e.replace(x,'')
        for r in sorted(os.listdir(f)): G.setdefault(f'mia{fig[3:]}_{e}',{}).setdefault(int(r[1:]),[]).append(f'{f}/{r}')
    return G
G=groups()
def circuit(p): return stim.Circuit(gzip.open(p+'/circuit.stim.gz','rt').read() if os.path.exists(p+'/circuit.stim.gz') else open(p+'/circuit.stim').read())
def isstab(g): return g.startswith(('mia3_','mia8_'))
def _raw(p):
    m=json.load(open(p+'/metadata.json')); n=m['shots']; f=lambda x:np.unpackbits(np.fromfile(f'{p}/{x}',np.uint8).reshape(n,-1),axis=1,bitorder='little'); return f('detection_events.b8')[:,:m['num_detectors']].astype(bool),f('obs_flips_actual.b8')[:,0].astype(bool)
def part(n,w): h=n//2; v=h*3//4; return {'train':slice(0,v),'val':slice(v,h),'cal':slice(0,h),'test':slice(h,n)}[w]
def data_of(g,r,w):
    """detections and logical flips of one group and round count"""
    assert w!='test' or ALLOW_TEST,'test shots are locked'
    D,O=zip(*[(d[part(len(d),w)],o[part(len(d),w)]) for d,o in (_raw(p) for p in G[g][r])]); D,O=np.concatenate(D),np.concatenate(O); return D,O^((D@xmask(g,r))%2==1) if isstab(g) else O
_xm={}
def xmask(g,r):
    """stability: the set of detectors whose parity is (logical bit) x (the readings of the first round), see stab.py. With it the two answers part at the start, and the beam keeps both"""
    if (g,r) not in _xm: _xm[g,r]=_xfind(g,r)
    return _xm[g,r]
def _xfind(g,r):
    c=circuit(G[g][r][0]); fl=list(c.flattened()); n=0; dets=[]; ob=set()
    for i in fl:
        if i.name in('M','MZ'): n+=len(i.targets_copy())
        if i.name=='DETECTOR': dets.append({n+t.value for t in i.targets_copy()})
        if i.name=='OBSERVABLE_INCLUDE': ob^={n+t.value for t in i.targets_copy()}
    # walk every reading of the logical bit back in time through its two-reading detectors
    v=np.zeros(len(dets),np.int64); by={}
    for k,d in enumerate(dets): by.setdefault(max(d),[]).append(k)
    cur=set(ob); moved=True
    while moved:
        moved=False
        for m in sorted(cur,reverse=True):
            ks=[k for k in by.get(m,()) if len(dets[k])<=2 and not v[k]]
            if ks: k=min(ks,key=lambda k:len(dets[k])); v[k]=1; cur^=dets[k]; moved=True; break
    return v
def when2(l,last,per): return ('s',int(l)) if l<EDGE2 else (('e',int(last-l)) if last-l<EDGE2 else ('b',int(l)%per))
def model2(g,r,extra=(),bins=()):
    key=hashlib.sha1(repr((sorted(dict(extra)),bins,EDGE2)).encode()).hexdigest()[:10]; f=f'{CACHE}/{g}_r{r:02d}_{key}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    os.makedirs(CACHE,exist_ok=True); m=_build(g,r,dict(extra),bins); pickle.dump(m,open(f+f'.{os.getpid()}','wb')); os.replace(f+f'.{os.getpid()}',f); return m
def _build(g,r,extra,bins):
    c=circuit(G[g][r][0]); X,tick,used,last=geometry(c); nd=len(X); per=2 if g.startswith('bos') else 1; top=int(X[:,2].max()); xm=xmask(g,r) if isstab(g) else np.zeros(nd,int); flat=list(c.flattened()); mech0=dem_mechs(c.detector_error_model(approximate_disjoint_errors=True))
    raw=kick_vectors(flat,[(i,q,P,(q,t)) for i,t in tick.items() for q in used for P in 'XZ'],c.num_qubits,nd,np.arange(nd)); mp={q:i for i,q in enumerate(used)}; best=None
    for sw in range(4):
        x,y=X[:,0],X[:,1]; a,b=[(x,y),(y,x),(x+y,x-y),(x-y,x+y)][sw]; ordr=np.lexsort((b,a,X[:,2])); pos=np.empty(nd,int); pos[ordr]=np.arange(nd); w=0; first=np.arange(nd)
        for (D,o) in mech0:
            l=min(pos[d] for d in D)
            for d in D: first[pos[d]]=min(first[pos[d]],l)
        w=sum(i-first[i] for i in range(nd))
        if best is None or w<best[0]: best=(w,sw,ordr,pos)
    _,sw,ordr,pos=best; lab=X[ordr]; W=lambda l:when2(l,top,per)+((sum(l>=b for b in bins),) if bins else ()); ix={(round(float(u),2),round(float(v),2),int(t)):i for i,(u,v,t,_) in enumerate(lab)}; mech={}; ck={}
    def name(D,o): l0=min(int(lab[d,2]) for d in D); return (W(l0),tuple(sorted((round(float(lab[d,0]),2),round(float(lab[d,1]),2),int(lab[d,2])-l0) for d in D)),o)
    for (D,o),p in mech0.items():
        if not D or p<=0: continue
        k=(tuple(sorted(int(pos[d]) for d in D)),o^(int(xm[list(D)].sum())&1)); mech[k]=p; ck[k]=name(*k)
    xs={}
    for (sh,o,pa),p in extra.items():
        for t in range(top+1):
            if t%per!=pa: continue
            D=[ix.get((u,v,t+dt)) for u,v,dt in sh]
            if None in D: continue
            k=(tuple(sorted(D)),o)
            if k not in mech: mech[k]=max(p,1e-7); ck[k]=('x',sh,o,pa)+((W(t)[-1],) if bins else ())
    xb=[int(pos[d]) for d in range(nd) if xm[d]]; XM=sum(1<<i for i in xb); grp={}; L=1<<nd
    for (q,t),vs in raw.items():
        u=[]
        for v in vs:
            n=0; z=v&(L-1)
            while z: d=(z&-z).bit_length()-1; n|=1<<int(pos[d]); z&=z-1
            o=(v>>nd&1)^(bin(n&XM).count('1')&1); u.append(n|(L if o else 0))
        grp[mp[q],t]=[v for v in u if v]
    nq=len(used); R=max(tick.values())+1; m=LT5(nd,[(list(D),o,p) for (D,o),p in mech.items()],grp,nq,R,lab[:,2].astype(int),np.full(nq,1e-3),np.full(nq,20.)); m.key=ordr; m.TT=r; m.lab=lab; m.ck=[ck[tuple(D),o] for D,o,p in m.mech]; m.used=used; m.sw=sw; m.co=c.get_final_qubit_coordinates()
    pp,pq,pr=m.ip[8:11]; m.kk=[(int(pq[x]),round(float(lab[i,0]),2),round(float(lab[i,1]),2),int(lab[i,2]-pr[x]),when2(int(pr[x]),top,per)) for i in range(nd) for x in range(pp[i],pp[i+1])]
    m.prep(); m.prep5(); return m
FLO=lambda g:1e-14 if isstab(g) else 1e-3
def rounds(g): return sorted(G[g])
def fails2(g,M,pr,w,leak=True,levels=LV,thr=4,out=None):
    f={}; ev=nll=n=0
    for r in M:
        D,O=data_of(g,r,w); l,e=decode(M[r],pr.args(M[r]),D,not leak,levels=levels,flo=FLO(g),thr=thr); f[r]=int(((l>0)!=O).sum()); ev+=np.maximum(e,-1e3).sum(); nll+=np.logaddexp(0,-np.where(O,1,-1)*l).sum(); n+=len(D)
        if out is not None: out[f'l{r}']=l.astype(np.float32); out[f'w{r}']=(l>0)!=O
    return f,ev/n,nll/n,n
if __name__=='__main__':
    for g in G: print(g,{r:len(v) for r,v in G[g].items()})
