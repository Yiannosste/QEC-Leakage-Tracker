"""Hardware d=3 memory: exact ML with label-trained static model (K=1) vs the same model plus one hidden leaked qubit (K=1+17)."""
import os,sys,time,json,numpy as np
os.environ.setdefault('LT_DATA','data'); os.environ.setdefault('EXT_OUT','work')
from model import dem_mechs,HWDecoder
from common import *
import torch,torch.nn as nn,torch.nn.functional as F
from offline_baselines import refit_dem
from learned_ml import LearnedML
from ml_sweep import dem_errors
sys.path.insert(0,os.environ.get('LANGE_ROOT','lange')); from gnnrnn.data import IBM_PATCHES
patch,mode,hours,thr=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); init=sys.argv[5] if len(sys.argv)>5 else ''
torch.set_num_threads(thr); torch.manual_seed(0); rng=np.random.default_rng(0)
anc,xt=IBM_PATCHES[patch]; runs=['T5','T10','T20']; os.makedirs('hw',exist_ok=True)
nb={}
for c,q in enumerate(anc):
    for n in (q-1,q+1,q-10,q+10): nb.setdefault(n,[]).append(c)
data=sorted(q for q,cs in nb.items() if len(cs)>=2); nq=len(data)+len(anc)
class R: pass
rs=[];keys={}
for run in runs:
    r=R(); r.name=run; D,O,dem=load_run(run,patch); r.tr=part_indices(D,'train'); r.va=part_indices(D,'val'); r.D=torch.tensor(D); r.y=torch.tensor(O.astype(np.float64)); lay=patch_layout(patch,run); r.T=T_of(run)
    errs=dem_errors(refit_dem(dem,D[r.tr])); r.ml=LearnedML(errs,lay[:,1],K=1 if mode=='static' else 1+nq)
    r.k=[]; r.p0=np.array([e[2] for e in errs]).clip(1e-6,.45); r.touch=[]
    for ds,o,p in errs:
        r0=min(lay[x,1] for x in ds) if ds else 0
        k=(o,tuple(sorted((int(lay[x,0]),int(lay[x,1]-r0),bool(lay[x,1]==0),bool(lay[x,1]==r.T)) for x in ds))); r.k.append(keys.setdefault(k,len(keys)))
    r.k=torch.tensor(r.k); rs.append(r)
KS=[k for k,_ in sorted(keys.items(),key=lambda x:x[1])]; nC=len(KS)
acc=np.zeros(nC);cnt=np.zeros(nC)
for r in rs:
    for k,p in zip(r.k.numpy(),r.p0): acc[k]+=np.log(2*p/(1-2*p)); cnt[k]+=1
theta=nn.Parameter(torch.tensor(acc/cnt)); par=[theta]; bias=nn.Parameter(torch.zeros(len(rs),dtype=torch.float64)); par.append(bias)
if mode!='static':
    # initial kick size: checks of a mechanism all touched by q -> strong shift
    S=torch.zeros(1+nq,nC,dtype=torch.float64)
    for j,(o,ds) in enumerate(KS):
        cs={c for c,*_ in ds}
        for i,q in enumerate(data):
            if cs and cs<=set(nb[q]): S[1+i,j]=1
        for c in range(len(anc)):
            if cs=={c}: S[1+len(data)+c,j]=1
    mask=S.clone(); kick=nn.Parameter(1.5*S.clone()); lpL=nn.Parameter(torch.full((nq,),np.log(2e-3),dtype=torch.float64)); ltau=nn.Parameter(torch.full((nq,),np.log(.1/.9),dtype=torch.float64)); par+=[kick,lpL,ltau]
def model(r,i,D):
    th=theta[r.k]+bias[i]
    if mode=='static': return r.ml(D,theta=th)
    K=1+nq; pl=torch.exp(lpL); back=torch.sigmoid(ltau)
    A=torch.zeros(K,K,dtype=torch.float64); A[0,1:]=pl; A[0,0]=1-pl.sum(); A[torch.arange(1,K),0]=back; A[torch.arange(1,K),torch.arange(1,K)]=1-back
    # bypass LearnedML softmax: write its trans/init as logs
    m=r.ml; del_=(kick*mask)
    L=torch.log1p(-torch.sigmoid(th.view(-1,1)+del_[:,r.k].T)); B=len(D); syn=D[:,m.order]; pi=A[0]
    H=pi.view(1,K,1).expand(B,K,2).clone()
    from torch.utils.checkpoint import checkpoint
    for lo in range(0,m.nd,16):
        hi=min(lo+16,m.nd); H=checkpoint(m._steps,H,syn,lo,hi,L,A,use_reentrant=False) if torch.is_grad_enabled() else m._steps(H,syn,lo,hi,L,A)
    H=H.sum(1); p0,p1=.5*(H[:,0]+H[:,1]),.5*(H[:,0]-H[:,1])
    if len(m.free):
        pf=.5*torch.sigmoid(th[m.free]); fl=.5-.5*torch.prod(1-2*pf*m.free_obs); p0,p1=p0*(1-fl)+p1*fl,p1*(1-fl)+p0*fl
    return torch.log(p1.clamp_min(1e-300))-torch.log(p0.clamp_min(1e-300))
st=dict(theta=theta,bias=bias) if mode=='static' else dict(theta=theta,bias=bias,kick=kick,lpL=lpL,ltau=ltau)
if init:
    s=torch.load(init)
    for k in s: st[k].data.copy_(s[k])
def ev(nmax):
    out={}
    with torch.no_grad():
        for i,r in enumerate(rs):
            va=r.va[:nmax]; f=0;ls=0
            for a in range(0,len(va),250):
                ix=va[a:a+250]; l=model(r,i,r.D[ix]); f+=int(((l>0)!=(r.y[ix]>0)).sum()); ls+=float(F.binary_cross_entropy_with_logits(l,r.y[ix],reduction='sum'))
            out[r.name]=(f,round(ls/len(va),5),len(va))
    return out
groups=[dict(params=[theta,bias],lr=1e-2 if not init else 3e-3)]+([] if mode=='static' else [dict(params=[kick,lpL,ltau],lr=2e-2)])
opt=torch.optim.Adam(groups); t0=time.time(); it=0; bs=256; print(mode,'classes',nC,'start',ev(2000),flush=True); best=9
P=np.array([.4,.35,.25]); nxt=t0+(300 if mode=="static" else 1500)
while time.time()-t0<hours*3600:
    i=rng.choice(3,p=P); r=rs[i]; ix=np.sort(rng.choice(r.tr,bs,replace=False)); l=model(r,i,r.D[ix]); loss=F.binary_cross_entropy_with_logits(l,r.y[ix]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(par,1.); opt.step(); it+=1
    if time.time()>nxt or it==20:
        nxt=max(nxt,time.time()+(420 if mode=="static" else 1500)); e=ev(2000); s=sum(x[1] for x in e.values()); print(it,int(time.time()-t0),e,flush=True)
        if s<best: best=s; torch.save({k:v.data.clone() for k,v in st.items()},f'hw/{patch}_{mode}.pt')
s=torch.load(f'hw/{patch}_{mode}.pt')
for k in s: st[k].data.copy_(s[k])
print('FULL VAL',mode,ev(10**9),flush=True)
