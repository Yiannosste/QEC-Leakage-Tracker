"""Is there a sea of weak correlated errors, each too rare to be found alone? Every pair of faults on nearby qubits in the same round that is not in the model yet
starts at the same tiny rate. EM learns one rate per group (distance, kind) and pulls every class towards the rate of its group (empirical Bayes).
The same EM on shots drawn from the model itself gives the zero level.
sea.py sample basis real|null rounds its shots out.pkl [seed]"""

import sys; from gev import *; from fsamp2 import fsample2
S,b,what,rs,its,nb,out=sys.argv[1],sys.argv[2],sys.argv[3],[int(x) for x in sys.argv[4].split(',')],int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; seed=int(sys.argv[8]) if len(sys.argv)>8 else 0
P='d5_at_q5_5'; t0=time.time(); log=lambda *a:print(*a,'%.0f s'%(time.time()-t0),flush=True); fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); pr0,M0=restore(S,P,b,fit,rs); ME={}; grp={}
for r in rs:
    c=stim.Circuit.from_file(path(S,P,b,r)+'/circuit_noisy_si1000.stim'); m=M0[r]; kind=m.xyz[:,3] if m.xyz.shape[1]>3 else None; C=candidates2(c,m,3.7)
    for D,o,d in C:
        k=key(m,D,o); par={(int(round(m.xyz[x,0]))%2) for x in D}; g=(round(float(d),1),len(D)>4,len(par)); grp.setdefault(k,g); grp[k]=min(grp[k],g)
    ME[r]=extend5(m,[(D,o) for D,o,d in C]); log('r',r,'base',len(m.mech),'extra',len(C),'classes',len(grp),'width',ME[r].width)
assert not pr0.side; pr=merge(P5(ME,False),pr0); names=list(pr.ci); isx=np.array([k in grp for k in names]); gs=sorted(set(grp.values())); gi=np.array([gs.index(grp[k]) if k in grp else -1 for k in names]); pr.p[isx]=2e-5; pr.p0=pr.p[:,0].copy(); rng=np.random.default_rng(seed)
if what=='real': tr={r:data(S,P,b,r,0,20000) for r in rs}
else: tr={r:(*fsample2(M0[r],pr0.args(M0[r],r),20000,np.random.default_rng(5+r+seed)),None) for r in rs}; tr={r:(D,O,np.zeros((len(D),1),np.uint8)) for r,(D,O,_) in tr.items()}
KAP=2e5; log(what,'groups',len(gs),'extra classes',int(isx.sum())); side=pr.side; h=[]

for it in range(its):
    A,ev,dead,nll,_=estep5(pr,ME,tr,rng,nb,True,dict(K=1000,dcut=1e-3,delta=1e-5)); keep=pr.p[isx].copy(); mstep5(pr,A,(it+1)**-.6 if it else 1.,True); C,N=pr.S['p'].sum(1),pr.S['n'].sum(1); rg=np.array([(C[gi==g].sum()+1e-3)/(N[gi==g].sum()+100) for g in range(len(gs))])
    new=(C*pr.W+KAP*rg[gi])/(N*pr.W+KAP); fac=new[isx]/keep[:,0]; pr.p[isx]=np.clip(new[isx]*np.clip(fac,.5,2)**.8,1e-9,.05)[:,None]; per=np.array([(ME[rs[-1]].R and sum(1 for k in ME[rs[-1]].ck if k in grp)) or 1]); w=np.bincount(pr.ix[rs[-1]],minlength=len(names)); tot=[(w*pr.p[:,0])[gi==g].sum()/rs[-1] for g in range(len(gs))]; h.append(ev)
    log(it,'ev %.3f'%ev,'extra events per round %.4f'%sum(tot),'| base events per round %.3f'%((w*pr.p.mean(1))[~isx].sum()/rs[-1]),'| above 1e-4:',int((pr.p[isx,0]>1e-4).sum()))
print('group (distance, more than 4 detectors, kinds): classes, mean rate, events per round')
for g,t in zip(gs,tot): print('  ',g,int((gi==gs.index(g)).sum()),'%.2e'%pr.p[gi==gs.index(g),0].mean(),'%.5f'%t)
pickle.dump(dict(names=names,p=pr.p,b0=pr.b0,b=pr.b,d=pr.d,t=pr.t,ki=list(pr.ki),grp=grp,ev=h,isx=isx),open(out,'wb'))
