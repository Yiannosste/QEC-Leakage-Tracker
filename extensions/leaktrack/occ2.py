"""leak posteriors of real shots against those of shots sampled from the learned model: numbers of leaks, lengths, neighbours. occ2.py fit.pkl r shots"""
import sys; from gev import *; from selfev import sample
f,r,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(11)
a2=dict(a); T=np.asarray(a['T']); a2['T']=T if T.ndim==3 else T[:,0]; Ds,Os=sample(m,a2,n,rng,True); D,O,Q=data(S,p,b,r,18000,18000+n)
c=stim.Circuit.from_file(path(S,p,b,10)+'/circuit_noisy_si1000.stim').get_final_qubit_coordinates(); P=np.array([[int(v) for v in c[int(i)]] for i in m.ids]); out={}
for name,X,Y in (('real',D,O),('model',Ds,Os)):
    t=time.time(); z=as6(m).run(X,K=1000,dcut=3e-4,delta=3e-5,flo=1e-3,learn=True,occ=True,**a); l,e,A,oc=z[0],z[1],z[2],z[3].astype(np.float32); out[name]=(l,e,oc,X.sum(1),(l>0)!=Y)
    print(name,'%.0f s'%(time.time()-t),'fails',int(((l>0)!=Y).sum()),'claimed %.1f'%(1/(1+np.exp(np.abs(l)))).sum(),'ev %.2f'%e.mean(),'mean leaked qubit-rounds per shot %.3f'%oc.sum((1,2)).mean(),'births %.3f'%(A['birth'].sum()/n),flush=True)
np.savez('gcache/occ2_%s_%d.npz'%(nm,r),P=P,**{f'{k}_{x}':v for k,z in out.items() for x,v in zip(('l','e','oc','cnt','w'),z)})
