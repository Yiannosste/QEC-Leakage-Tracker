"""Google 72Q memory data (Zenodo 13273331, set2). sample_11 = very likely the run without leakage removal (DQLR), sample_07 = with it.
First half of the shots (0..24999) = calibration and validation, second half = test (not touched here)."""
import sys,os,json,pickle,time,numpy as np,stim
from boston import geometry
from lt3 import LT3
import bl
from bl import Params,estep,mstep,gates,leads
G72=os.environ.get('G72_ROOT','google_72Q_set2'); HALF=25000; RSG=list(range(5,51,5)); os.makedirs('gcache',exist_ok=True)
def rd(p,n,k): return np.unpackbits(np.fromfile(p,np.uint8).reshape(n,-1),axis=1,bitorder='little')[:,:k]
def path(S,patch,b,r): return f'{G72}/{S}/{patch}/{b}/r{r:02d}'
def shots(S,patch,b,r,lo=0,hi=HALF):
    p=path(S,patch,b,r); m=json.load(open(p+'/metadata.json')); n=m['shots']; nd=stim.Circuit.from_file(p+'/circuit_noisy_si1000.stim').num_detectors
    return rd(p+'/detection_events.b8',n,nd)[lo:hi],rd(p+'/obs_flips_actual.b8',n,1)[lo:hi,0].astype(bool)
def pred(S,patch,b,r,dec,lo=0,hi=HALF): return rd(f'{path(S,patch,b,r)}/decoding_results/{dec}/obs_flips_predicted.b8',50000,1)[lo:hi,0].astype(bool)
def data_det(c):
    # detectors that contain a final data readout = several records of the last measurement block
    n=0; last=0; out=[]; first={}
    ms=[i for i in c.flattened() if i.name=='M']; tail=len(ms[-1].targets_copy()); tot=c.num_measurements
    for i in c.flattened():
        if i.name=='M': n+=len(i.targets_copy())
        elif i.name=='DETECTOR': out.append(any(n+t.value>=tot-tail for t in i.targets_copy()))
    return np.array(out)
def make(c,edge=3,per=1,order=None):
    X,tick,used,last=geometry(c); lk=np.zeros(c.num_qubits,bool); lk[used]=True; best=None
    for o in ('x','y') if order is None else (order,):
        d=LT3.from_circuit(c,pL=1e-3,tau=20.,order=o,pos_xyz=X[:,:3],tick_rounds=tick,leakable=lk)
        if best is None or d.mean_width<best.mean_width: best=d; best.order=o
    b=best; key=b.key; oo=b.order; mp_={q:i for i,q in enumerate(used)}; nu=len(used)
    b=LT3(b.nd,b.mech,{(mp_[q],r_):gates(v) for (q,r_),v in b.grp.items() if q in mp_},nu,b.R,b.lay,np.full(nu,1e-3),np.full(nu,20.)); b.key=key; b.order=oo
    G=set()
    for i in c.flattened():
        if i.name in ('CX','CZ') and not any(x.is_sweep_bit_target for x in i.targets_copy()): t=[mp_[x.value] for x in i.targets_copy()]; G|={(x,y) for x,y in zip(t[::2],t[1::2])}|{(y,x) for x,y in zip(t[::2],t[1::2])}
    dm=np.full((nu,nu),99)
    for q in range(nu):
        fr=[q]; k=0; seen={q}
        while fr:
            for z in fr: dm[q,z]=k
            fr=[y for x in fr for (z,y) in G if z==x and y not in seen]; fr=list(dict.fromkeys(fr)); seen|=set(fr); k+=1
    b=b.prep(); b.ids=np.array(used); b.dm=dm; Y=X[b.key].copy(); Y[data_det(c)[b.key],0]+=.01; b.xyz=Y;  # the shift tells final data detectors from ancilla detectors at the same place
    last=int(Y[:,2].max())
    def when(l): l=int(l); return ('s',l) if l<edge else (('e',last-l) if last-l<edge else ('b',l%per))
    b.ck=[]
    for D,o,p in b.mech: l0=min(int(Y[x,2]) for x in D); b.ck.append((when(l0),o,tuple(sorted((float(Y[x,0]),float(Y[x,1]),int(Y[x,2])-l0) for x in D))))
    pq,pr=b.ip[9],b.ip[10]; pp=b.ip[8]; b.kk=[None]*b.np
    for i in range(b.nd):
        for p in range(pp[i],pp[i+1]): b.kk[p]=(int(pq[p]),when(pr[p]),float(Y[i,0]),float(Y[i,1]),int(Y[i,2])-int(pr[p]))
    b.last=last; return b
def model(S,patch,b,r):
    f=f'gcache/{S}_{patch}_{b}_r{r:02d}.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    m=make(stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim')); pickle.dump(m,open(f,'wb')); return m
def dem_rates(m,dem):
    """rates of the model's mechanisms taken from another error model (0 when missing)"""
    from lt2 import dem_mechs
    pos=np.empty(m.nd,int); pos[m.key]=np.arange(m.nd); d={(tuple(sorted(int(x) for x in pos[list(D)])),o):p for (D,o),p in dem_mechs(dem).items() if D}
    v=np.array([d.pop((tuple(D),o),0.) for D,o,p in m.mech]); return v,d
def fit(S,patch,b,mode,nit,nb,dcut,delta,rs=RSG,lo=0,hi=20000,hop=False,thr=1,step=.6,log=print,tag='',init=None,K=1000,seed=0):
    M={r:model(S,patch,b,r) for r in rs}; pr=Params(M); pr.W=4.; pr.hop=hop; leak=mode=='leak'; rng=np.random.default_rng(seed); kw=dict(K=K,dcut=dcut,delta=delta)
    if init: pr.load(init); pr.hop=hop
    tr={('',r):shots(S,patch,b,r,lo,hi)[0] for r in rs}; t0=time.time(); hist=[]
    for it in range(nit):
        A,ev,dead=estep(pr,M,tr,rng,nb,leak,kw,thr); mstep(pr,A,(it+1)**-step if it else 1.,leak,1.); hist.append(round(ev,3))
    out=dict(S=S,patch=patch,basis=b,mode=mode,tag=tag,time=round(time.time()-t0),ratio=round(float(pr.p.sum()/pr.p0.sum()),3),ev=hist[-3:],dead=dead if nit else 0)
    if leak: out.update(birth=[round(float(x),6) for x in pr.b],init=[round(float(x),5) for x in pr.b0],back=[round(float(x),3) for x in pr.d],ids=M[rs[-1]].ids.tolist())
    log(json.dumps(out),flush=True); return pr,M
