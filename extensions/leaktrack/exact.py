"""Exactness check with leakage. A few qubits may leak. I list every possible leak history of these qubits, compute the exact probability of
the syndrome and the logical bit for each one with an independent method (Walsh-Hadamard sweep, numpy), and add them up with their weights.
The tracker with a very wide beam must give the same numbers. exact.py T shots"""
import sys,itertools,time,numpy as np,stim; from lt3 import LT3; from lt5 import LT5; from lt6 import LT6; from lt2 import dem_mechs; from leaky_sampler import LeakySampler,memory_circuit; from collections import defaultdict
def sweep(ms,nd,dets):
    """ms: (sorted detectors, obs, p). returns log P(syndrome) and P(L=1 | syndrome) by an exact sweep in the Fourier domain"""
    n=len(dets); bf=defaultdict(list); [bf[m[0][0]].append(m) for m in ms]; H=np.ones((n,2)); op=[]; lz=np.zeros(n)
    for d in range(nd):
        for x in sorted({y for D,_,_ in bf[d] for y in D}|{d}):
            if x not in op: op.append(x); H=np.concatenate([H,H],1)
        idx=np.arange(H.shape[1])
        for D,o,p in bf[d]:
            m=(1 if o else 0)|sum(1<<(1+op.index(x)) for x in D); v=idx&m; par=np.zeros(len(idx),int)
            while v.any(): par^=v&1; v=v>>1
            H=H*np.where(par,1-2*p,1.)
        c=1+op.index(d); V=H.reshape(n,-1,2,1<<c); s=(1-2.*dets[:,d])[:,None,None]; H=.5*(V[:,:,0]+s*V[:,:,1]).reshape(n,-1); z=np.maximum(H[:,0],1e-300); lz+=np.log(z); H=H/z[:,None]; op.remove(d)
    return lz,np.clip((1-H[:,1])/2,0,1)
def main(T,n,sets,p=4e-3,pL=.03,tau=3.,seed=5):
    c=memory_circuit(3,T,p); S=LeakySampler(c); R=S.rounds; nd=c.num_detectors; flat=S.flat; ends=set(S.round_end); r=0; ticks=[]
    for i,ins in enumerate(flat):
        if ins.name=='TICK' and i>=S.started_at and r<R: ticks.append((i,r))
        if i in ends: r+=1
    xyz=c.get_detector_coordinates(); X=np.array([xyz[i] for i in range(nd)]); key=np.lexsort((X[:,1],X[:,0],X[:,2])); pos=np.empty(nd,int); pos[key]=np.arange(nd)
    base=[(tuple(sorted(int(x) for x in pos[list(D)])),o,q) for (D,o),q in dem_mechs(c.detector_error_model(approximate_disjoint_errors=True)).items() if D]
    def flips(i,q,P):
        """detectors and logical flipped by one Pauli inserted at instruction i: noiseless circuit with that one error"""
        d=stim.Circuit()
        for j,ins in enumerate(flat):
            if j==i: d.append(P+'_ERROR',[q],1.0)
            if ins.name in ('X_ERROR','Z_ERROR','DEPOLARIZE1','DEPOLARIZE2'): continue
            d.append(stim.CircuitInstruction(ins.name,ins.targets_copy(),[]) if ins.name in ('M','MR','MX') else ins)
        D,O=d.compile_detector_sampler(seed=1).sample(1,separate_observables=True); return tuple(sorted(int(pos[x]) for x in np.nonzero(D[0])[0])),int(O[0,0])
    for qs in sets:
        t=time.time(); mask=np.zeros(S.nq,bool); mask[qs]=True; S.leakable=mask; D,O,_=S.sample(max(n,64),pL,tau,seed=seed); D=D[:n]; dk=D[:,key].astype(int)
        kick={(q,rr):[flips(i,q,P) for i,r_ in ticks if r_==rr for P in 'XZ'] for q in qs for rr in range(R)}
        num=np.full((n,2),-np.inf); k=0
        for h in itertools.product((0,1),repeat=len(qs)*R):
            h=np.array(h).reshape(len(qs),R); lw=0.
            for a in range(len(qs)):
                for rr in range(R): was=rr>0 and h[a,rr-1]; pr=(1-1/tau) if was else pL; lw+=np.log(pr if h[a,rr] else 1-pr)
            ms=base+[(D_,o,.5) for a,q in enumerate(qs) for rr in range(R) if h[a,rr] for D_,o in kick[q,rr] if D_]; lz,p1=sweep(ms,nd,dk); k+=1
            with np.errstate(divide='ignore'): num=np.logaddexp(num,np.stack([lw+lz+np.log(1-p1),lw+lz+np.log(p1)],1))
        ex_l=num[:,1]-num[:,0]; ex_e=np.logaddexp(num[:,0],num[:,1]); m=LT3.from_circuit(c,pL=pL,tau=tau,leakable=mask).prep()
        for name,cl,kw in (('lt3',LT3,{}),('lt5',LT5,{}),('lt6 balanced',LT6,dict(flo=1e-3))):
            x=m
            if cl is not LT3: import copy; x=copy.copy(m); x.__class__=cl; x.prep5()
            l,e=x.run(D,K=400000,delta=1e-16,dcut=0.,**kw); b,_=x.run(D,K=400000,delta=1e-16,dcut=0.,blind=True,**kw); print('T',T,'leakable qubits',qs,'histories',k,'shots',n,name,'max |dLLR| %.2e  max |d log evidence| %.2e'%(np.abs(l-ex_l).max(),np.abs(e-ex_e).max()),'| LLR without leak tracking differs by up to %.1f'%np.abs(b-ex_l).max(),'%.0f s'%(time.time()-t),flush=True)
if __name__=='__main__':
    T,n=int(sys.argv[1]),int(sys.argv[2]); S=LeakySampler(memory_circuit(3,T,4e-3)); dq,mq=S.data_q,S.measure_q; print('data',dq,'measure',mq)
    main(T,n,[[dq[4],mq[3]],[dq[0],dq[1]],[dq[3],mq[0]]])
