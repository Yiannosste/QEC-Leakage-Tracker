"""Third scoring on Google 72Q, d=5 (FROZEN_google3.json): the final version. New in it: leaks that are born in a CZ gate together with a flip of the partner, and an absent (not random) leaked data qubit.
Offline cascade and online beam (3 rounds ahead) on the test shots 25000..49999, which the earlier version has already been scored on.
gtest3.py part parts   -> gtest3/{run}_{basis}_{offline|online}_r{rounds}.npz, score with gscore3.py"""
import sys; sa=sys.argv; sys.argv=['x']; from absent import *
C=json.load(open('FROZEN_google3.json')); lo,hi=C['test_from'],C['test_from']+C['test_shots']; os.makedirs('gtest3',exist_ok=True); LV=[tuple(x) for x in C['levels']]
if __name__=='__main__':
    jobs=[(S,b,r) for r in C['rounds'] for S in ('sample_11','sample_07') for b in 'XZ']
    for S,b,r in jobs[int(sa[1])::int(sa[2])]:
        g={k:f'gtest3/{S}_{b}_{k}_r{r}.npz' for k in ('offline','online')}
        if all(os.path.exists(x) for x in g.values()): continue
        t=time.time(); fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(f'gfit3/{S}_{P}_{b}.pkl','rb')); pv,M,_c=loadA(S,b,[r],z,fit,z['kind']); m,a=as6(M[r]),pv.args(M[r],r); D,O,_=data(S,P,b,r,lo,hi)
        l,e=cas(m,D,a,levels=LV,flo=C['floor']); np.savez_compressed(g['offline'],llr=l.astype(np.float32),ev=e.astype(np.float32))
        l,e=m.run(D,K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,la=1,lag=1,**a)[:2]; np.savez_compressed(g['online'],llr=l.astype(np.float32),ev=e.astype(np.float32)); print('scored',S,b,r,round(time.time()-t),'s',flush=True)
