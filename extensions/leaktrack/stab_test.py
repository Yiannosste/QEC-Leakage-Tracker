"""Scores frozen models on all 17 stability runs. stab_test.py FROZEN_stability.json val|test [threads] [only group,..]
val: any time. test: needs the frozen file committed in git, and never scores a run twice. Answers per shot: stab/{part}/{run}_{version}.npz"""
import sys,json,hashlib,os,subprocess; F,part=sys.argv[1:3]; thr=int(sys.argv[3]) if len(sys.argv)>3 else 4; J=json.load(open(F)); only=sys.argv[4].split(',') if len(sys.argv)>4 else None
os.environ['STAB_KINDS']=J['kinds']; os.environ['STAB_BINS']=','.join(map(str,J['bins']))
if part=='test': assert not subprocess.check_output(['git','status','--porcelain','--',F]).strip() and subprocess.check_output(['git','ls-files',F]).strip(),'commit the frozen file first'
import stab; from stab import *
stab.ALLOW_TEST=part=='test'; os.makedirs(f'stab/{part}',exist_ok=True)
for r in J['models']: assert hashlib.sha256(open(r['file'],'rb').read()).hexdigest()==r['sha256'],r['file']
for r in J['models']:
    g,v=r['group'],r['version']; Ts=setg(g); suf='' if g=='base' else '_alpha'+g
    if only and g not in only: continue
    cl=classes(P); z=pickle.load(open(r['file'],'rb'))
    for T in Ts:
        f=f'stab/{part}/T{T}{suf}_{v}.npz'
        if os.path.exists(f): continue
        m=model(P,T,cl,z.get('extra',{}),z['q']); pr=par({T:m},z); assert all(k in z['ci'] for k in pr.ci) and (not r['leak'] or all(k in z['ki'] for k in pr.ki)); D,O=shots(P,T,part); t=time.time(); c=time.process_time()
        l,e=decode(m,pr.args(m),D,not r['leak'],levels=[tuple(x) for x in r['levels']],flo=1e-14,thr=thr); w=(l>0)!=O; np.savez_compressed(f,llr=l.astype(np.float32),wrong=w)
        print(part,f'T{T}{suf}',v,'shots',len(D),'failures',int(w.sum()),'%.0f s, %.2f ms of one core per round'%(time.time()-t,(time.process_time()-c)/len(D)/T*1e3),flush=True)
