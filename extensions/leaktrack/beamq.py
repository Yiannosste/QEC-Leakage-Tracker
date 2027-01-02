"""How far is the beam from the exact sum? Shots are sampled from the learned model itself, so an exact decoder would fail exactly as often as it claims.
beamq.py fit.pkl r shots seed"""
import sys; from gev import *; from selfev import sample
f,r,n,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(seed)
a2=dict(a); T=np.asarray(a['T']); a2['T']=T if T.ndim==3 else T[:,0]; D,O=sample(m,a2,n,rng,mode=='leak'); L={}; print(nm,'r',r,'model shots',n,{k:(v if np.isscalar(v) or v is None else 'array') for k,v in a.items()},flush=True)
for dc,K,fl in ((1e-3,1000,1e-3),(1e-4,1000,1e-3),(1e-4,5000,1e-3),(1e-5,5000,1e-3),(1e-5,30000,1e-4),(1e-6,60000,1e-4)):
    t=time.time(); l,e=as6(m).run(D,blind=mode!='leak',K=K,dcut=dc,delta=dc/10,flo=fl,**a); L[dc,K]=l; q=1/(1+np.exp(np.abs(l))); print('dcut %g K %d floor %g'%(dc,K,fl),'failures',int(((l>0)!=O).sum()),'claimed %.1f'%q.sum(),'evidence %.3f'%e.mean(),'%.0f us/round'%((time.time()-t)/n/r*1e6),flush=True); np.savez(f'gcache/beamq_{nm}_{r}_{seed}.npz',O=O,D=D,**{f'l{i}':x for i,x in enumerate(L.values())})
