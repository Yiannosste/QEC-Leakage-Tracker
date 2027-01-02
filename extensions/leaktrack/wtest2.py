"""Google Willow, long runs (130 to 250 rounds), so that the fit covers the same rounds as Google's published numbers. Same fits, same decoder, same settings as FROZEN_wil.json.
wtest2.py part parts [mode] [rounds]       output wtest2/wil_{patch}_{basis}_{mode}_r{r}.npz"""
import sys,os; A=sys.argv[1:]; sys.argv=['x']; from wilpipe import *; import wilpipe,resource,gc,fastmodel; fastmodel.on()   # fastmodel builds the same model with 15 times less memory (checked: same mechanisms, same classes)
part,parts=int(A[0]),int(A[1]); mode=A[2] if len(A)>2 else 'leak'; F2=json.load(open('FROZEN_wil2.json')); CF=json.load(open('FROZEN_wil.json')); RT=eval(A[3]) if len(A)>3 else F2['rounds']; assert set(RT)<=set(F2['rounds']); lo,n=F2['test_from'],F2['test_shots']; os.makedirs('wtest2',exist_ok=True)
jobs=[(r,p,b) for r in RT for p in F2['patches'] for b in 'XZ']
for r,p,b in jobs[part::parts]:
    g=f'wtest2/wil_{p}_{b}_{mode}_r{r}.npz'
    if os.path.exists(g): continue
    t=time.time(); c=time.process_time(); fit=pickle.load(open(f'wfit/wil_{p}_{b}_{mode}_free.pkl','rb')); o=decode('wil',p,b,mode,fit,[r],lo,lo+n,CF['d5'])[r]; np.savez_compressed(g,llr=o[0].astype(np.float32),ev=o[1].astype(np.float32)); wilpipe._M.clear(); fastmodel._R.clear(); del o,fit; gc.collect()
    print('scored',g,round(time.time()-t),'s, cpu %.0f s = %.0f us per round and shot, peak memory %.1f GB'%(time.process_time()-c,(time.process_time()-c)/n/r*1e6,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6),flush=True)
