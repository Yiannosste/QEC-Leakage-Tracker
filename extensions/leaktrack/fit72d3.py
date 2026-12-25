"""label-free fit of a small (d = 3) patch of the 72-qubit chip, same settings as FROZEN_google.json, then the same model in the format of the pair passes.
fit72d3.py sample patch basis"""
import sys; S,p,b=sys.argv[1:4]; import os; os.environ['PATCH']=p; sys.argv=['x']
import gpipe,gev,json,pickle; CF=json.load(open('FROZEN_google.json')); C=CF['d3']; f=f'gfit/{S}_{p}_{b}_leak_ev.pkl'; f0=f.replace('_ev','_free')
if not os.path.exists(f0): pickle.dump(gpipe.fitfree(S,p,b,'leak',C),open(f0,'wb'))
if not os.path.exists(f): pickle.dump(gev.fitev(S,p,b,'leak',pickle.load(open(f0,'rb')),C),open(f,'wb'))
from pairx import *
rs=[10,20,30,40,50]; fit=fitof(S,b); z=dict(ev=[],kind='old'); old,M=gev.restore(S,p,b,fit,rs); pv=PV(M,old,[]); z.update(pack(pv,[],rs)); z['ev']=[]; z['kind']='old'; g=f'innov/w0_72_{p}_{b}.pkl'; pickle.dump(z,open(g,'wb')); print(g,'classes',len(z['ci']),'kicks',len(z['ki']),'qubits',len(z['b']))
D,O,_=data(S,p,b,10,20000,20500); O=O.ravel().astype(bool); pv2,M2,_x=loadany(S,b,[10],z,fit); l,e=cas(as6(M2[10]),D,pv2.args(M2[10],10)); l2,e2=cas(as6(M[10]),D,old.args(M[10],10)); print('new loader: failures',int(((l>0)!=O).sum()),'the fit itself',int(((l2>0)!=O).sum()),'largest difference %.2g'%np.abs(l-l2).max(),flush=True)
