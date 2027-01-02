"""One-time test of a model with found error groups (pairx.py format, engine lt10 or lt11) from a frozen settings file.
xtest.py FROZEN.json run part parts      (or "next" in place of part parts: take the next file that nobody has started)  -> {out}/{sample}_{patch}_{basis}_{offline|online}_r{rounds}.npz
The file names the models with their sha256, the shots of every round count, the beam levels, and if the online version runs too."""
import sys,json,hashlib,os; A=sys.argv[1:]; J=json.load(open(A[0])); C=J['runs'][A[1]]; os.environ['CHIP']=C['chip']; os.environ['PATCH']=C['patch']; sys.argv=['x']
from pairx import *; from small import build; import resource,gc
if J['engine']=='lt11.cpp': from lt11 import as11 as as10   # the same sums as lt10, faster
else: from lt10 import as10
S,LV,FL=C['sample'],[tuple(x) for x in J['levels']],J['floor']; os.makedirs(C['out'],exist_ok=True)
for b,f in C['models'].items(): assert hashlib.sha256(open(f,'rb').read()).hexdigest()[:16]==C['models_sha256'][b],f
jobs=[(b,int(r)) for r in C['shots'] for b in 'XZ']; queue=A[2]=='next'
def mine(b,r):
    try: os.close(os.open(f'{C["out"]}/.{A[1]}_{b}_r{r}',os.O_CREAT|os.O_EXCL)); return True
    except FileExistsError: return False
def make(b,r): z=pickle.load(open(C['models'][b],'rb')); pv,M,_x=loadany(S,b,[r],z,fitof(S,b)); return as10(M[r]),pv.args(M[r],r)
for b,r in sorted(jobs,key=lambda x:-x[1]) if queue else jobs[int(A[2])::int(A[3])]:
    lo,hi=C['shots'][str(r)]; g={k:f'{C["out"]}/{S}_{P}_{b}_{k}_r{r}.npz' for k in C.get('kinds') or (['offline','online'] if C['online'] else ['offline'])}
    if all(os.path.exists(x) for x in g.values()) or queue and not mine(b,r): continue
    t=time.time(); m,a=build(lambda:make(b,r)); D=data(S,P,b,r,lo,hi)[0]; assert len(D)==hi-lo; c=time.process_time(); c1=c2=0; u=None
    if 'offline' in g: u=[cas(m,D[i:i+1000],a,levels=LV,flo=FL) for i in range(0,len(D),1000)]; c1=time.process_time()-c; np.savez_compressed(g['offline'],llr=np.concatenate([x[0] for x in u]).astype(np.float32),ev=np.concatenate([x[1] for x in u]).astype(np.float32),first=lo)
    if 'online' in g:
        w=J['online_settings']; c=time.process_time(); u=[m.run(D[i:i+1000],K=w['K'],dcut=w['cut'],delta=w['cut']/10,flo=FL,la=w['la'],lag=w['lag'],**a)[:2] for i in range(0,len(D),1000)]; c2=time.process_time()-c
        np.savez_compressed(g['online'],llr=np.concatenate([x[0] for x in u]).astype(np.float32),ev=np.concatenate([x[1] for x in u]).astype(np.float32),first=lo)
    print('scored',S,P,b,r,'shots',len(D),round(time.time()-t),'s | cpu per round and shot: offline %.0f us, online %.0f us | peak memory %.1f GB'%(c1/len(D)/r*1e6,c2/len(D)/r*1e6,max(resource.getrusage(x).ru_maxrss for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))/1e6),flush=True); del m,a,u; gc.collect()
