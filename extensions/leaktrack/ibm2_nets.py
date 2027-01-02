"""VoteNet and StreamNet (../code/votenet.py, streamnet.py) for the ibm_miami stability runs, as the rival that also learns with labels.
Same shots as the leak decoder: learning half only, last quarter of it = validation. First the networks see simulated shots of the authors' circuits (their noise, no leakage), then the real ones.
One stream per check position of the code, plus one for the product of the checks that make the logical bit.
ibm2_nets.py prep out.npz                  (CPU, needs stim: packs real learning shots, simulated shots, layouts)
ibm2_nets.py train in.npz outdir [key=value]  (GPU or CPU, needs only torch)
ibm2_nets.py pack_test out.npz             (test shots, only after the freeze)
ibm2_nets.py apply in.npz modeldir out.npz"""
import sys,os,time,json,numpy as np
def layout(c):
    from boston import geometry
    X,tick,used,last=geometry(c); mq=[]; dq=[]; ob=set()
    for i in c.flattened():
        if i.name in('M','MZ'): mq+=[t.value for t in i.targets_copy()]
        if i.name=='DETECTOR': dq.append({mq[len(mq)+t.value] for t in i.targets_copy()})
        if i.name=='OBSERVABLE_INCLUDE': ob|={mq[len(mq)+t.value] for t in i.targets_copy()}
    pos=sorted({(round(float(a),2),round(float(b),2)) for a,b,_,_ in X}); l0=int(X[:,2].min()); co=c.get_final_qubit_coordinates()
    # a position is of the logical type when its check qubits are ones that the logical bit is read from
    st=np.array([pos.index((round(float(a),2),round(float(b),2))) for a,b,_,_ in X]); typ=np.zeros(len(pos),bool)
    for s,q in zip(st,dq):
        if q&ob: typ[s]=True
    return st,X[:,2].astype(int)-l0,typ
if sys.argv[1] in('prep','pack_test'):
    import ibm2; from ibm2 import *
    test=sys.argv[1]=='pack_test'; ibm2.ALLOW_TEST=test; Z={}; NS=dict(pair.split('=') for pair in sys.argv[3:]).get('ns','60000')
    for g in [g for g in G if isstab(g)]:
        for r in rounds(g):
            c=circuit(G[g][r][0]); st,la,ty=layout(c); k=f'{g}|{r}'; Z[k+'|st'],Z[k+'|la'],Z[k+'|ty']=st,la,ty
            for w in (('test',) if test else ('cal',)): D,O=data_of(g,r,w); Z[k+'|D'+w]=np.packbits(D,axis=1); Z[k+'|O'+w]=O
            if not test: D,O=c.compile_detector_sampler(seed=7).sample(int(NS),separate_observables=True); Z[k+'|Dsim']=np.packbits(D,axis=1); Z[k+'|Osim']=O[:,0]
    np.savez_compressed(sys.argv[2],**Z); print('packed',len(Z),os.path.getsize(sys.argv[2])); sys.exit()
import torch,torch.nn as nn,torch.nn.functional as F; dev='cuda' if torch.cuda.is_available() else 'cpu'
def feat(D,st,la,ty):
    """[N, S+1, T, 5]: event, is there a detector, running value (+-1), position from both ends"""
    N=len(D); S=len(ty); T=int(la.max())+1; E=torch.zeros(N,S,T,device=dev); V=torch.zeros(S,T,device=dev); s,l=torch.as_tensor(st,device=dev),torch.as_tensor(la,device=dev); d=torch.as_tensor(D,device=dev).float(); E[:,s,l]=d; V[s,l]=1
    C=E.cumsum(2)%2; t=torch.as_tensor(ty,device=dev); P=E[:,t].sum(1)%2; q=C[:,t].sum(1)%2; ev=torch.cat([E,P[:,None]],1); val=torch.cat([V,torch.ones(1,T,device=dev)],0).expand(N,-1,-1); rv=1-2*torch.cat([C,q[:,None]],1); pos=torch.arange(T,device=dev).float()
    return torch.stack([ev,val,rv,(pos/40).expand(N,S+1,T),((T-1-pos)/40).expand(N,S+1,T)],3)
class Block(nn.Module):
    def __init__(s,h,heads=2): super().__init__(); s.rnn=nn.GRU(h,h//2,1,batch_first=True,bidirectional=True); s.att=nn.MultiheadAttention(h,heads,batch_first=True); s.n1,s.n2,s.n3=nn.LayerNorm(h),nn.LayerNorm(h),nn.LayerNorm(h); s.ff=nn.Sequential(nn.Linear(h,2*h),nn.ReLU(),nn.Linear(2*h,h))
    def forward(s,x):
        N,S,T,h=x.shape; y,_=s.rnn(x.reshape(N*S,T,h)); x=s.n1(x+y.reshape(N,S,T,h)); z=x.permute(0,2,1,3).reshape(N*T,S,h); y,_=s.att(z,z,z,need_weights=False); x=s.n2(x+y.reshape(N,T,S,h).permute(0,2,1,3)); return s.n3(x+s.ff(x))
def box(L): return -2*torch.atanh(torch.prod(-torch.tanh(L/2),1).clamp(-1+1e-6,1-1e-6))
class Stream(nn.Module):
    def __init__(s,ty,h=48,blocks=2): super().__init__(); s.ty=torch.as_tensor(ty); s.inp=nn.Linear(5,h); s.emb=nn.Parameter(.1*torch.randn(len(ty)+1,h)); s.blocks=nn.ModuleList(Block(h) for _ in range(blocks)); s.vote=nn.Sequential(nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,f):
        x=s.inp(f)+s.emb[None,:,None]
        for b in s.blocks: x=b(x)
        L=s.vote(x)[...,0].sum(2); return L[:,-1]+box(L[:,:-1][:,s.ty.to(L.device)])
class Vote(nn.Module):
    def __init__(s,ty,h=96,drop=0.): super().__init__(); S=len(ty)+1; s.inp=nn.Sequential(nn.Linear(3*S+2,h),nn.ReLU()); s.rnn=nn.GRU(h,h,2,batch_first=True,bidirectional=True,dropout=drop); s.vote=nn.Sequential(nn.Linear(2*h,h),nn.ReLU(),nn.Linear(h,1))
    def forward(s,f): x=torch.cat([f[:,:,:,:3].permute(0,2,1,3).flatten(2),f[:,0,:,3:]],2); y,_=s.rnn(s.inp(x)); return s.vote(y)[...,0].sum(1)
def main():
    o=dict(x.split('=') for x in sys.argv[4:]); opt=lambda k,d:type(d)(o[k]) if k in o else d; Z=np.load(sys.argv[2]); out=sys.argv[3]; os.makedirs(out,exist_ok=True); gs=sorted({k.split('|')[0] for k in Z.files}); full=opt('full',0); t0=time.time(); log={}
    for g in gs:
        rs=sorted({int(k.split('|')[1]) for k in Z.files if k.startswith(g+'|')}); L={r:[Z[f'{g}|{r}|{x}'] for x in('st','la','ty')] for r in rs}; U=lambda a,r:np.unpackbits(a,axis=1)[:,:len(L[r][0])]; sim={r:(U(Z[f'{g}|{r}|Dsim'],r),Z[f'{g}|{r}|Osim']) for r in rs}; cal={r:(U(Z[f'{g}|{r}|Dcal'],r),Z[f'{g}|{r}|Ocal']) for r in rs}; v=len(cal[rs[0]][1])*3//4; tr={r:((D,O) if full else (D[:v],O[:v])) for r,(D,O) in cal.items()}; va={r:(D[v:],O[v:]) for r,(D,O) in cal.items()}
        for name,mk in (('stream',Stream),('vote',Vote)):
            f=f'{out}/{g}_{name}'
            if os.path.exists(f+'.pt'): continue
            torch.manual_seed(opt('seed',0)); rng=np.random.default_rng(opt('seed',0)); net=mk(L[rs[0]][2]).to(dev)
            def run(data,steps,lr,bs,wd,call=None,every=100):
                op=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=wd); sc=torch.optim.lr_scheduler.OneCycleLR(op,max_lr=lr,total_steps=steps,pct_start=.1)
                for i in range(steps):
                    r=rs[rng.integers(len(rs))]; D,O=data[r]; ix=rng.integers(0,len(D),bs); loss=F.binary_cross_entropy_with_logits(net(feat(D[ix],*L[r])),torch.as_tensor(O[ix],device=dev).float()); op.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); op.step(); sc.step()
                    if call and (i+1)%every==0: call(i+1)
            @torch.no_grad()
            def score(data):
                net.eval(); l={r:torch.cat([net(feat(D[i:i+1000],*L[r])) for i in range(0,len(D),1000)]).cpu().numpy() for r,(D,O) in data.items()}; net.train(); e={r:int(((l[r]>0)!=data[r][1]).sum()) for r in l}; n=sum(len(x[1]) for x in data.values()); return l,sum(e.values())/n,float(np.concatenate([np.logaddexp(0,-np.where(data[r][1],1,-1)*l[r]) for r in l]).mean())
            pre=f'{opt("pre",out)}/{g}_{name}_pre.pt'
            if os.path.exists(pre): net.load_state_dict(torch.load(pre,map_location=dev))
            else: run(sim,opt('psteps',6000),2e-3,512,0.); torch.save(net.state_dict(),pre)
            H=[(0,)+score(va)[1:]]; best=[H[0][2],{k:x.clone() for k,x in net.state_dict().items()}]
            def keep(i):   # the step with the best validation likelihood is the one I keep
                H.append((i,)+score(va)[1:])
                if H[-1][2]<best[0]: best[:]=[H[-1][2],{k:x.clone() for k,x in net.state_dict().items()}]
            call=keep if not full else None
            st=json.load(open(opt('steps_from','x')))[g+'_'+name] if 'steps_from' in o else opt('steps',2000)
            run(tr,st,opt('lr',5e-4),opt('bs',256),opt('wd',.05),call,opt('every',50))
            if not full: net.load_state_dict(best[1])
            l,e,n=score(va); torch.save(net.state_dict(),f+'.pt'); np.savez_compressed(f+'_val.npz',**{f'l{r}':x for r,x in l.items()}); log[g+'_'+name]=H; print(g,name,'hist (step, val fail, nll)',[(a,round(b,4),round(c,4)) for a,b,c in H],'%.0f s'%(time.time()-t0),flush=True); json.dump(log,open(f'{out}/hist_{g}_{name}.json','w'))
def apply():
    Z=np.load(sys.argv[2]); R={}
    for g in sorted({k.split('|')[0] for k in Z.files}):
        for name,mk in (('stream',Stream),('vote',Vote)):
            net=None
            for r in sorted({int(k.split('|')[1]) for k in Z.files if k.startswith(g+'|')}):
                L=[Z[f'{g}|{r}|{x}'] for x in('st','la','ty')]
                if net is None: net=mk(L[2]).to(dev); net.load_state_dict(torch.load(f'{sys.argv[3]}/{g}_{name}.pt',map_location=dev)); net.eval()
                D=np.unpackbits(Z[f'{g}|{r}|Dtest'],axis=1)[:,:len(L[0])]
                with torch.no_grad(): R[f'{g}|{r}|{name}']=torch.cat([net(feat(D[i:i+1000],*L)) for i in range(0,len(D),1000)]).cpu().numpy()
    np.savez_compressed(sys.argv[4],**R)
if __name__=='__main__': main() if sys.argv[1]=='train' else apply()
