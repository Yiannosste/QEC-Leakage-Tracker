"""Sycamore through the final recipe of Willow: the first fit without labels (sycpipe.py free), the search for missing error pairs (passes2.sh), the last stage with labels (lab3.py).
CHIP=syc PATCH=d3_at_.. SAMPLE=syc_even|syc_odd
syc4.py start basis out.pkl                   the first fit in the format of the pair passes
syc4.py val basis model.pkl ..  [rounds=..]   validation shots 20000..24999 of the learning half, next to Google's decoders on the same shots
syc4.py run script.py args ..                 runs a script of the 72-qubit chip (vg.py, absent.py, absent2.py) on this data, d=5 only"""
import sys,os; A=sys.argv[1:]; sys.argv=['x']
from pairx import *; import sycpipe,syc,time; from lt11 import as11
S=os.environ['SAMPLE']; RS=list(syc.RSY)
if A[0]=='start':
    b,out=A[1:3]; fit=fitof(S,b); z=dict(ev=[],kind='old'); import gev; old,M=gev.restore(S,P,b,fit,RS); pv=PV(M,old,[]); z.update(pack(pv,[],RS)); z['ev']=[]; z['kind']='old'
    D,O,_=data(S,P,b,13,20000,20500); O=O.ravel().astype(bool); pv2,M2,_x=loadany(S,b,[13],z,fit); l,e=cas(as6(M2[13]),D,pv2.args(M2[13],13)); l2,e2=cas(as6(M[13]),D,old.args(M[13],13)); d=np.abs(l-l2).max(); assert d<1e-3,d
    pickle.dump(z,open(out,'wb')); print(out,'classes',len(z['ci']),'failures',int(((l>0)!=O).sum()),'difference to the first fit %.2g'%d,flush=True)
if A[0]=='val':
    b=A[1]; o=dict(x.split('=') for x in A[2:] if '=' in x); fs=[x for x in A[2:] if '=' not in x]; rs=[int(x) for x in o['rounds'].split(',')] if 'rounds' in o else RS; fit=fitof(S,b); os.makedirs('sval',exist_ok=True); E={}
    for f in fs:
        nm=os.path.basename(f)[:-4]; z=pickle.load(open(f,'rb')); q=f'sval/{S}_{P}_{b}_{nm}.npz'; old=dict(np.load(q)) if os.path.exists(q) else {}; todo=[r for r in rs if f'llr{r}' not in old]
        for r in todo:
            pv,M,_x=loadany(S,b,[r],z,fit); m,a=as11(M[r]),pv.args(M[r],r); D=data(S,P,b,r,20000,25000)[0]; t=time.process_time(); u=[cas(m,D[i:i+1000],a) for i in range(0,len(D),1000)]; old[f'llr{r}']=np.concatenate([x[0] for x in u]).astype(np.float32); old[f'ev{r}']=np.concatenate([x[1] for x in u]).astype(np.float32); old[f't{r}']=(time.process_time()-t)/5000/r*1e6
        if todo: np.savez_compressed(q,**old)
        E[nm]={r:(old[f'llr{r}']>0)!=data(S,P,b,r,20000,25000)[1] for r in rs}; E[nm+' nll']=np.mean([np.logaddexp(0,-np.where(data(S,P,b,r,20000,25000)[1],1,-1)*old[f'llr{r}']).mean() for r in rs]); E[nm+' ev']=np.mean([old[f'ev{r}'].mean() for r in rs]); E[nm+' us']=np.mean([old[f't{r}'] for r in rs])
    for k,d in (('tn','tensor_network_contraction'),('bm','belief_matching')): E[k]={r:sycpipe.pred(S,P,b,r,d,20000,25000)!=data(S,P,b,r,20000,25000)[1] for r in rs}
    print('VAL',S,P,b,' | '.join('%s %d%s%s'%(k,sum(int(x.sum()) for x in v.values()),' (%.3f %%)'%(100*syc.ler([v[r].mean() for r in rs],5000,rs)) if len(rs)>4 else '',' nll %.5f ev %.4f %.0f us'%(E[k+' nll'],E[k+' ev'],E[k+' us']) if k+' ev' in E else '') for k,v in E.items() if isinstance(v,dict)),flush=True)
if A[0]=='run':
    import runpy; os.makedirs('gfit',exist_ok=True); sys.argv=A[1:]; assert P=='d5_at_q5_5'
    for b in 'XZ':
        g,f=f'gfit/{S}_{P}_{b}_leak_ev.pkl',os.path.abspath(f'sfit/{S}_{P}_{b}_leak_free.pkl')
        if os.path.exists(f) and not os.path.exists(g):
            try: os.symlink(f,g)
            except FileExistsError: pass
    runpy.run_path(A[1],run_name='__main__')
