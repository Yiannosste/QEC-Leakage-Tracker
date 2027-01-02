"""Where does the gain come from, the noise model or the sum? Google Willow, validation shots 20000..24999. Labels are used only to count failures.
The noise models that Google tuned on labels (shipped with the data for Libra and for matching) go into my sum, and my learned noise goes into correlated matching (PyMatching).
CHIP=wil PATCH=.. whatgainsw.py basis model.pkl model_without_found_errors.pkl rounds out.json fine|two"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from wilpipe import pred; from lt11 import as11; from dems import edges,todem,match,summ; import g72,stim,json,time
b,f1,f0,rs,out,how=A[0],A[1],A[2],[int(x) for x in A[3].split(',')],A[4],A[5]; S='wil'; LO,HI=20000,25000; R={}; fit=fitof(S,b); LV=dict(levels=[(1e-4,1000,0.)],flo=1e-3) if how=='fine' else {}
G={'Libra':'libra_decoder_with_rl_optimized_prior','Harmony':'harmony_decoder_with_rl_optimized_prior','correlated matching (Google)':'correlated_matching_decoder_with_rl_optimized_prior'}; T='Google, tuned on labels'
def cut(m,D,a): q=[cas(m,D[i:i+500],a,**LV) for i in range(0,len(D),500)]; return np.concatenate([x[0] for x in q]),np.concatenate([x[1] for x in q])
z1,z0=[pickle.load(open(f,'rb')) for f in (f1,f0)]; pv1,M1,_x=loadany(S,b,rs,z1,fit); pv0,M0,_x=loadany(S,b,rs,z0,fit)
for r in rs:
    t=time.time(); D,O,_=data(S,P,b,r,LO,HI); O=O.ravel().astype(bool); p=g72.path(S,P,b,r); c=stim.Circuit.from_file(p+'/circuit_noisy_si1000.stim'); g=lambda d:stim.DetectorErrorModel.from_file(f'{p}/decoding_results/{d}/error_model.dem'); E=edges(c); f={}; ev={}
    for n,d in G.items(): f[f'{n} | {T}']=pred(S,P,b,r,d,LO,HI)
    f['correlated matching | '+T]=match(g(G['correlated matching (Google)']),D); m1,m0=M1[r],M0[r]; a1,a0=pv1.args(m1,r),pv0.args(m0,r)
    dem,x=todem(m1,np.asarray(a1['mp']),E); f['correlated matching | mine, final without leaks']=match(dem,D)
    def put(n,q): f['my sum | '+n]=q[0]>0; ev[n]=float(q[1].mean()); print('  ',n,int((f['my sum | '+n]!=O).sum()),'%.0f s'%(time.time()-t),flush=True)
    q=[summ(c,g(G['Libra']),D[i:i+2500],**LV) for i in range(0,len(D),2500)]; put(T+' (Libra)',[np.concatenate([x[k] for x in q]) for k in (0,1)])
    put('mine, final without leaks',cut(as11(m1),D,dict(a1,blind=True))); put('mine, no found errors',cut(as11(m0),D,a0)); put('mine, final',cut(as11(m1),D,a1))
    R[r]=dict(failures={k:int((x!=O).sum()) for k,x in f.items()},log_evidence=ev,cut_failed=float(x)); json.dump(R,open(out,'w'),indent=1); np.savez_compressed(out.replace('.json',f'_r{r}.npz'),O=O,**f); print(P,b,r,'%.0f s'%(time.time()-t),R[r],flush=True)
