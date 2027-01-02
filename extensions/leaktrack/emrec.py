"""Check of the label-free learning: simulate shots with a different leak rate and leak time for every qubit, learn them from the syndrome alone, compare with the truth.
emrec.py d T shots iterations seed threads"""
import sys,json,time,numpy as np,stim; from lt3 import LT3; from leaky_sampler import LeakySampler,memory_circuit
def sample(S,n,pq,tq,seed):
    """LeakySampler.sample with one leak rate and one leak time per qubit"""
    rng=np.random.default_rng(seed); N=-(-n//64)*64; sim=stim.FlipSimulator(batch_size=N,num_qubits=S.nq,disable_stabilizer_randomization=True,seed=int(rng.integers(2**62))); lk=np.zeros((S.nq,N),bool); occ=np.zeros(S.nq); r=0; ends=set(S.round_end)
    def step(l): u=rng.random(l.shape); return (l&(u>=1/tq[:,None]))|(~l&(u<pq[:,None]))
    for i,ins in enumerate(S.flat):
        if ins.name=='TICK' and i>=S.started_at and r<S.rounds and lk.any():
            for P in 'XZ': sim.broadcast_pauli_errors(pauli=P,mask=lk,p=.5)
        if i==S.started_at: lk=step(lk)
        sim.do(ins)
        if i in ends:
            r+=1; occ+=lk.mean(1)
            if r<S.rounds: lk=step(lk)
    return sim.get_detector_flips().T[:n].astype(np.uint8),sim.get_observable_flips().T[:n,0].astype(bool),occ/S.rounds
if __name__=='__main__':
    d,T,n,nit,seed,thr=map(int,sys.argv[1:7]); c=memory_circuit(d,T,3e-3); S=LeakySampler(c); rng=np.random.default_rng(seed); data=np.array(S.data_q); meas=np.array(S.measure_q)
    pq=np.zeros(S.nq); tq=np.full(S.nq,10.); pq[data]=10**rng.uniform(-4,-2.3,len(data)); tq[data]=rng.uniform(4,30,len(data)); lk=np.zeros(S.nq,bool); lk[data]=True
    D,O,occ=sample(S,n,pq,tq,seed+1); Dv,Ov,_=sample(S,4000,pq,tq,seed+2)
    m=LT3.from_circuit(c,pL=1e-3,tau=10.,leakable=lk,pos_xyz=None); m=m.prep()
    X=np.array([c.get_detector_coordinates()[i] for i in range(c.num_detectors)])[m.key]; last=int(X[:,2].max()); cl={}; ix=[]
    for a,o,p in m.mech:
        l0=min(int(X[x,2]) for x in a); w=('s',l0) if l0<2 else ('e',last-l0) if last-l0<2 else 'b'; ix.append(cl.setdefault((w,o,tuple(sorted((X[x,0],X[x,1],int(X[x,2])-l0) for x in a))),len(cl)))
    ix=np.array(ix); nc=len(cl); true=m.mp.copy(); pc=np.full(nc,3e-3); cnt=np.bincount(ix,minlength=nc); b=np.where(lk,1e-3,0.); t=np.full(S.nq,.1); St=None; kw=dict(K=1000,dcut=1e-3,delta=1e-4,threads=thr)
    act=m.pB>0; h=[]; t0=time.time(); nb=min(n,2000 if d==3 else 400); order=rng.permutation(n)
    def args(): return dict(mp=np.clip(pc,1e-7,.4)[ix],pB=np.where(act,b[:,None],0),pD=np.repeat(t[:,None],m.R,1))
    def test(**k): l,e=m.run(Dv,**{**kw,**k}); return int(((l>0)!=Ov).sum())
    for it in range(nit):
        j=order[(it*nb)%n:(it*nb)%n+nb]; l,e,A,oc=m.run(D[j],learn=True,occ=True,**kw,**args()); k=len(j); o=oc.sum(0); g=(it+1)**-.6
        N=[np.bincount(ix,A['err'],nc),(A['birth']*act).sum(1),k*act[:,0]+((k-o[:,:-1])*act[:,1:]).sum(1),A['back'][:,1:].sum(1),(A['back']+A['stay'])[:,1:].sum(1),np.array([k])]; St=N if St is None else [(1-g)*x+g*y for x,y in zip(St,N)]
        pc=(St[0]+1e-6)/(cnt*St[5][0]); b=np.where(lk,(St[1]+.02)/(St[2]+20),0); t=(St[3]+.5)/(St[4]+5); h.append(round(float(e.mean()),3))
    x,y=np.log10(pq[data]),np.log10(b[data]); r=np.corrcoef(x,y)[0,1]; big=pq[data]>1e-3; u=1/t[data]
    res=dict(d=d,T=T,shots=n,used=min(n,nit*nb),iters=nit,ev=h[:2]+h[-3:],corr_log_rate=round(float(r),3),rms_log10=round(float(np.sqrt(np.mean((x-y)**2))),3),true_rate=[float('%.3g'%v) for v in pq[data]],learned_rate=[float('%.3g'%v) for v in b[data]],true_tau=[round(float(v),1) for v in tq[data]],learned_tau=[round(float(v),1) for v in u],true_leaked=[round(float(v),4) for v in occ[data]],
        pauli_ratio=round(float(np.average(pc[ix]/true,weights=true)),3),fails=dict(learned=test(**args()),truth=test(pB=np.where(act,pq[:,None],0),pD=np.repeat(1/tq[:,None],m.R,1)),start=test(),blind=test(blind=True)),sec=round(time.time()-t0))
    print(json.dumps(res),flush=True)
