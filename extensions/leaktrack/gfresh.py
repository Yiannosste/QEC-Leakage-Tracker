"""Second test on Google 72Q, d=5, on fresh shots (FROZEN_google2.json): the offline decoder of the first test once more, and the online version. gfresh.py part parts   -> gfresh/, score with: gscore.py gfresh 35000 15000 out.json"""
import sys; sa=sys.argv; from gev import *
if __name__=='__main__':
    C2=json.load(open('FROZEN_google2.json')); C=json.load(open('FROZEN_google.json'))['d5']; lo=C2['test_from']; hi=lo+C2['test_shots']; os.makedirs('gfresh',exist_ok=True); p='d5_at_q5_5'; LV=[tuple(x) for x in C['levels']]
    jobs=[(S,b,mode) for mode in ('leak','blind') for S in ('sample_11','sample_07') for b in 'XZ']; rs=eval(sa[3]) if len(sa)>3 else RSG
    for S,b,mode in jobs[int(sa[1])::int(sa[2])]:
        n=f'{S}_{p}_{b}_{mode}'; names=['ev']+(['on3'] if mode=='leak' else [])
        if all(os.path.exists(f'gfresh/{n}_{k}.npz') for k in names): continue
        t=time.time(); fit=pickle.load(open(f'gfit/{n}_ev.pkl','rb')); pr,M=restore(S,p,b,fit,rs); out={k:{} for k in names}; assert not pr.side; print('model',n,round(time.time()-t),'s',flush=True)
        for r in rs:
            X,O,Q=data(S,p,b,r,lo,hi); m=as6(M[r]); a=pr.args(M[r],r); l,e,u=cascade(m,X,None,a,mode!='leak',levels=LV,flo=C['floor']); out['ev'][f'llr{r}']=l.astype(np.float32); out['ev'][f'ev{r}']=(e+pr.evfix(M[r],r,Q)).astype(np.float32)
            if mode=='leak': l,e=m.run(X,K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,la=1,lag=1,**a); out['on3'][f'llr{r}']=l.astype(np.float32); out['on3'][f'ev{r}']=(e+pr.evfix(M[r],r,Q)).astype(np.float32)
        for k in names: np.savez_compressed(f'gfresh/{n}_{k}.npz',**out[k])
        print('scored',n,names,round(time.time()-t),'s',flush=True)
