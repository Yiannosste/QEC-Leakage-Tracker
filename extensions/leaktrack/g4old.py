"""The earlier versions of my decoder on the fresh 7 and 19 round files of sample_07 (FROZEN_google4.json): the first frozen version with and without leak tracking (engine and settings of FROZEN_google.json) and the version before the found error groups (FROZEN_google3.json).
g4old.py part parts     -> g4old/{basis}_{earlier|notrack|v3}_r{rounds}.npz"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from absent import *; import gev
C=json.load(open('FROZEN_google4.json')); C1=json.load(open('FROZEN_google.json')); C3=json.load(open('FROZEN_google3.json')); S='sample_07'; os.makedirs('g4old',exist_ok=True)
jobs=[(b,int(r),k) for r in C['runs']['fresh']['shots'] for b in 'XZ' for k in ('v3','earlier','notrack')]
for b,r,k in jobs[int(A[0])::int(A[1])]:
    g=f'g4old/{b}_{k}_r{r}.npz'; lo,hi=C['runs']['fresh']['shots'][str(r)]
    if os.path.exists(g): continue
    t=time.time()
    if k=='v3':
        fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(f'gfit3/{S}_{P}_{b}.pkl','rb')); pv,M,_c=loadA(S,b,[r],z,fit,z['kind']); m,a=as6(M[r]),pv.args(M[r],r); D,O,_=data(S,P,b,r,lo,hi); u=[cas(m,D[i:i+1000],a,levels=[tuple(x) for x in C3['levels']],flo=C3['floor']) for i in range(0,len(D),1000)]; l,e=np.concatenate([x[0] for x in u]),np.concatenate([x[1] for x in u])
    else:
        mode='leak' if k=='earlier' else 'blind'; o=gev.decode(S,P,b,mode,pickle.load(open(f'gfit/{S}_{P}_{b}_{mode}_ev.pkl','rb')),[r],lo,hi,C1['d5'])[r]; l,e=o[0],o[1]
    np.savez_compressed(g,llr=l.astype(np.float32),ev=e.astype(np.float32),first=lo); print('scored',b,k,r,round(time.time()-t),'s',flush=True)
