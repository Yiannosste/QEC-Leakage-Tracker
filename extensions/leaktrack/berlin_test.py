"""One-time test on the ibm_berlin memory runs from a frozen settings file. berlin_test.py FROZEN_berlin.json [threads]
Every model scores the 10,000 test shots of each run (80/10/10 split of Lange et al., seed 42) once and saves the log-odds: {out}/{patch}_T{T}_{version}.npz"""
import sys,json,hashlib,os; J=json.load(open(sys.argv[1])); thr=int(sys.argv[2]) if len(sys.argv)>2 else 1
from berlin import *
os.makedirs(J['out'],exist_ok=True)
for r in J['models']: assert hashlib.sha256(open(r['file'],'rb').read()).hexdigest()==r['sha256'],r['file']
for r in J['models']:
    P,v=r['patch'],r['version']; z=pickle.load(open(r['file'],'rb')); cl=classes(P); Ts=J['rounds']
    if all(os.path.exists(f"{J['out']}/{P}_T{T}_{v}.npz") for T in Ts): continue
    M={T:model(P,T,cl,z.get('extra',{}),z['q']) for T in Ts}; pr=Par(M).load(z); assert len(pr.ci)==len(z['ci']),'the model file and the classes differ'
    for T in Ts:
        f=f"{J['out']}/{P}_T{T}_{v}.npz"
        if os.path.exists(f): continue
        D,O=shots(P,T,J.get('part','test')); t=time.time(); c=time.process_time()
        l,e=decode(M[T],pr.args(M[T]),D,not r['leak'],levels=[tuple(x) for x in r['levels']],thr=thr); np.savez_compressed(f,llr=l.astype(np.float32),ev=e.astype(np.float32),wrong=(l>0)!=O)
        print('scored',P,T,v,'shots',len(D),'%.0f s, %.2f ms of one core per round'%(time.time()-t,(time.process_time()-c)/len(D)/T*1e3),flush=True)
