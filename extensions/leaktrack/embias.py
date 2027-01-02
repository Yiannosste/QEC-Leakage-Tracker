"""Why are the learned leak rates a bit low? One E step at the true parameters: are the expected leaks and returns right, and does a finer beam change them?"""
import sys; from emrec import *
d,T,n,seed=3,20,4000,int(sys.argv[1]) if len(sys.argv)>1 else 7
c=memory_circuit(d,T,3e-3); S=LeakySampler(c); rng=np.random.default_rng(seed); data=np.array(S.data_q); pq=np.zeros(S.nq); tq=np.full(S.nq,10.); pq[data]=10**rng.uniform(-4,-2.3,len(data)); tq[data]=rng.uniform(4,30,len(data)); lk=np.zeros(S.nq,bool); lk[data]=True
D,O,occ=sample(S,n,pq,tq,seed+1); m=LT3.from_circuit(c,pL=1e-3,tau=10.,leakable=lk).prep(); act=m.pB>0
for dc,K in ((1e-3,1000),(1e-4,3000),(1e-5,10000)):
    l,e,A,oc=m.run(D,learn=True,occ=True,K=K,dcut=dc,delta=dc/10,pB=np.where(act,pq[:,None],0),pD=np.repeat(1/tq[:,None],m.R,1)); o=oc.sum(0)
    bi=(A['birth']*act).sum(1); ex=n*act[:,0]+((n-o[:,:-1])*act[:,1:]).sum(1); ba=A['back'][:,1:].sum(1); st=(A['back']+A['stay'])[:,1:].sum(1)
    print('dcut',dc,'ev %.4f'%e.mean(),'new rate / true rate after one step',np.round((bi/ex)[data]/pq[data],2),'all qubits together %.3f'%(bi[data].sum()/(ex[data]*pq[data]).sum()),'| leak time new/true',np.round((st/ba)[data]/tq[data],2),'| leaked share, posterior/true %.3f'%(o[data].sum()/n/m.R/occ[data].sum()),flush=True)
