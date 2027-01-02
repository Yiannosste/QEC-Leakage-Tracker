"""Which shots fail more often than the model says: with or without leaks? Leak posterior of every qubit on the whiteness shots (real or drawn from the model).
whogap.py sample basis model.pkl rounds first last innov.npz [sim]  -> writes innov*_occ.npy (shots, qubits, rounds)"""
from absent import *; from fsamp2 import fsample2
S,b,f,r,a0,a1,inn=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; sim=len(sys.argv)>8; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(f,'rb')); pv,M=loadA(S,b,[r],z,fit,z.get('kind','old'))[:2]; m0=M[r]; m=as6(m0); a=pv.args(m0,r)
D=fsample2(m0,a,a1-a0,np.random.default_rng(a0+7))[0] if sim else data(S,P,b,r,a0,a1)[0]; F=np.load(inn); assert (F['X']==D[:,m0.key]).all(); t=time.time()
oc=np.concatenate([m.run(D[k:k+250],K=1000,dcut=1e-3,delta=1e-4,flo=1e-3,learn=True,occ=True,**a)[3] for k in range(0,len(D),250)]).astype(np.float32); np.save(inn.replace('.npz','_occ.npy'),oc); print('sim' if sim else 'real','%.0f s'%(time.time()-t),oc.shape,flush=True)
