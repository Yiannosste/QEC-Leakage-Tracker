"""the frozen Willow fit in the format of the pair passes (no gate leaks, old kick basis: the chip removes leakage). CHIP=wil PATCH=.. wstart.py basis [out.pkl]"""
from pairx import *
b=sys.argv[1]; S='wil'; fit=fitof(S,b); rs=[10,30]; z=dict(ev=[],kind='old')
import gev; old,M=gev.restore(S,P,b,fit,rs); pv=PV(M,old,[]); z.update(pack(pv,[],rs)); z['ev']=[]; z['kind']='old'; f=sys.argv[2] if len(sys.argv)>2 else f"innov/w0_{P[6:]}_{b}.pkl"; pickle.dump(z,open(f,'wb')); print(f,'classes',len(z['ci']),'kicks',len(z['ki']),'qubits',len(z['b']))
D,O,_=data(S,P,b,10,20000,20500); O=O.ravel().astype(bool)
pv2,M2,_x=loadany(S,b,[10],z,fit); m,a=as6(M2[10]),pv2.args(M2[10],10); l,e=cas(m,D,a); print('new loader: failures',int(((l>0)!=O).sum()),'evidence %.4f'%e.mean())
m=as6(M[10]); l2,e2=cas(m,D,old.args(M[10],10)); print('frozen model: failures',int(((l2>0)!=O).sum()),'evidence %.4f'%e2.mean(),'largest difference %.2g'%np.abs(l-l2).max())
