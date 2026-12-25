"""One-round leaks on the data qubits at a fixed rate, every other rate learned again without labels. Is the real chip then explained?
slfix.py fit.pkl b d iterations shots out.pkl"""
import sys; from gev import *
f,b0,d0,nit,nb,out=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]; nm=os.path.basename(f)[:-4]; w=nm.split('_'); S,p,b='_'.join(w[:2]),'_'.join(w[2:6]),w[6]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,RSG); m=M[10]
c=stim.Circuit.from_file(path(S,p,b,10)+'/circuit_noisy_si1000.stim'); mq=[t.value for ins in c.flattened() if ins.name in ('M','MR','MZ','MX','MRZ') for t in ins.targets_copy()]; data_q=set(mq[-(25 if p[:2]=='d5' else 9):]); isd=np.array([q in data_q for q in m.ids])
def fix(): pr.b[:]=np.where(isd,b0,1e-7); pr.b0[:]=pr.b; pr.d[:]=d0; pr.t[:]=.5
fix(); pr.S=None; rng=np.random.default_rng(3); tr={r:data(S,p,b,r,0,20000) for r in RSG}; t0=time.time()
for it in range(nit): A,ev,dead,nll,_=estep5(pr,M,tr,rng,nb,True,dict(K=1000,dcut=3e-4,delta=3e-5)); mstep5(pr,A,(it+1)**-.6 if it else 1.,True); fix(); print(it,round(time.time()-t0),'s ev %.3f'%ev,'sum of rates %.4f'%(pr.p[pr.ix[RSG[-1]]].mean(1).sum()/M[RSG[-1]].R),flush=True)
pickle.dump(pick(pr,fit['cl']),open(out,'wb'))
