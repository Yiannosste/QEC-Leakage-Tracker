"""How many failures could a model with the right short leaks save? Simulated shots: learned static model + short leaks of known rate on data qubits, decoded with and without them.
slgain.py fit.pkl b d r shots seed"""
import sys; from gev import *; from fsamp import fsample
f,b0,d0,r,n,seed=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S,p,b='_'.join(w[:2]),'_'.join(w[2:6]),w[6]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; m6=as6(m)
c=stim.Circuit.from_file(path(S,p,b,r)+'/circuit_noisy_si1000.stim'); mq=[t.value for ins in c.flattened() if ins.name in ('M','MR','MZ','MX','MRZ') for t in ins.targets_copy()]; data_q=set(mq[-25:]); isd=np.array([q in data_q for q in m.ids])
pr.b[:]=np.where(isd,b0,1e-7); pr.b0[:]=pr.b; pr.d[:]=d0; pr.t[:]=.5; a=pr.args(m,r); X,Y=fsample(m,a,n,np.random.default_rng(seed),True); LV=[(1e-3,1000,3.),(1e-4,1000,0.)]; R={}
for k,bl in (('static',True),('short leaks',False)): t=time.process_time(); l,e,u=cascade(m6,X,None,a,bl,levels=LV,flo=1e-3); R[k]=(l>0)!=Y; print(k,'failures',int(R[k].sum()),'of',n,'claimed %.0f'%(1/(1+np.exp(np.abs(l)))).sum(),'%.0f us per round'%((time.process_time()-t)/n/r*1e6),flush=True)
print('b %.0e'%b0,'detection rate %.4f'%X.mean(),'only static fails',int((R['static']&~R['short leaks']).sum()),'only leak model fails',int((R['short leaks']&~R['static']).sum()))
