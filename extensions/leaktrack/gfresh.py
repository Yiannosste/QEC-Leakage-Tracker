"""Second test on Google 72Q, d=5, on fresh shots (FROZEN_google2.json): the offline decoder of the first test once more, and the online version. gfresh.py part parts   -> gfresh/, score with: gscore.py gfresh 35000 15000 out.json"""
import sys; sa=sys.argv; from gev import *
if __name__=='__main__':
    C2=json.load(open('FROZEN_google2.json')); C=json.load(open('FROZEN_google.json'))['d5']; lo=C2['test_from']; hi=lo+C2['test_shots']; os.makedirs('gfresh',exist_ok=True); p='d5_at_q5_5'
    jobs=[(S,b,k) for k in ('leak_ev','leak_on3','blind_ev') for S in ('sample_11','sample_07') for b in 'XZ']
    for S,b,k in jobs[int(sa[1])::int(sa[2])]:
        n=f'{S}_{p}_{b}'; g=f'gfresh/{n}_{k}.npz'; mode=k.split('_')[0]
        if os.path.exists(g): continue
        t=time.time(); fit=pickle.load(open(f'gfit/{n}_{mode}_ev.pkl','rb')); out={}
        for r in RSG:
            if k!='leak_on3': l,e,O,u=decode(S,p,b,mode,fit,[r],lo,hi,C)[r]
            else: pr,M=restore(S,p,b,fit,[r]); X,O,Q=data(S,p,b,r,lo,hi); assert not pr.side; l,e=as6(M[r]).run(X,K=1000,dcut=1e-4,delta=1e-5,flo=1e-3,la=1,lag=1,**pr.args(M[r],r))
            out[f'llr{r}']=l.astype(np.float32); out[f'ev{r}']=e.astype(np.float32)
        np.savez_compressed(g,**out); print('scored',g,round(time.time()-t),'s',flush=True)
