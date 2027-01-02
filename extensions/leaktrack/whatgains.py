"""Where does the gain come from, the noise model or the sum? Google 72Q, d = 5, validation shots 20000..24999. Labels are used only to count failures.
Two cross checks: Google's best noise model (tuned on labels, shipped with the data) goes into my sum, and my learned noise model goes into a standard decoder (correlated matching, PyMatching).
whatgains.py sample basis rounds(comma) out.json"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from gev import *; from pairx import loadany,fitof,cas; from lt11 import as11; from dems import edges,todem,match,summ
S,b,rs,out=A[0],A[1],[int(x) for x in A[2].split(',')],A[3]; P_='d5_at_q5_5'; LO,HI=20000,25000; R={}
HR='harmony_decoder_with_rl_optimized_prior'; CR='correlated_matching_decoder_with_rl_optimized_prior'; BR='belief_matching_decoder_with_rl_optimized_prior'; HC='harmony_decoder_with_prior_from_detector_correlations'; CC='correlated_matching_decoder_with_prior_from_detector_correlations'
fitb=pickle.load(open(f'gfit/{S}_{P_}_{b}_blind_ev.pkl','rb')); prb,Mb=restore(S,P_,b,fitb,rs); fit=fitof(S,b); z=pickle.load(open(f"innov/v4_{S[-2:]}_{b}_1.pkl",'rb')); pv,M,_x=loadany(S,b,rs,z,fit)
for r in rs:
    t=time.time(); D,O,_=data(S,P_,b,r,LO,HI); p=path(S,P_,b,r); c=stim.Circuit.from_file(p+'/circuit_noisy_si1000.stim'); g=lambda d:stim.DetectorErrorModel.from_file(f'{p}/decoding_results/{d}/error_model.dem'); E=edges(c); f={}
    for n,d in (('Harmony | Google, tuned on labels',HR),('correlated matching (Google) | Google, tuned on labels',CR),('belief matching | Google, tuned on labels',BR),('Harmony | Google, from correlations',HC),('correlated matching (Google) | Google, from correlations',CC)): f[n]=pred(S,P_,b,r,d,LO,HI)
    f['correlated matching | Google, tuned on labels']=match(g(CR),D)
    mb=Mb[r]; db,x1=todem(mb,prb.args(mb,r)['mp'],E); f['correlated matching | mine, ordinary errors']=match(db,D)
    m4=M[r]; a4=pv.args(m4,r); d4,x4=todem(m4,np.asarray(a4['mp']),E); f['correlated matching | mine, final without leaks']=match(d4,D); t1=time.time()-t
    l,e=summ(c,g(HR),D); f['my sum | Google, tuned on labels']=l>0; ev={'Google, tuned on labels':float(e.mean())}
    l,e=summ(c,g(HC),D); f['my sum | Google, from correlations']=l>0; ev['Google, from correlations']=float(e.mean())
    l,e=cas(as11(mb),D,dict(prb.args(mb,r),blind=True)); f['my sum | mine, ordinary errors']=l>0; ev['mine, ordinary errors']=float(e.mean())
    v=f'innov/val/{S}_{b}_v4_{S[-2:]}_{b}_1_r{r}_5000.npz'
    if os.path.exists(v): q=np.load(v); l,e=q['l'],q['e']
    else: l,e=cas(as11(m4),D,a4)
    f['my sum | mine, final']=l>0; ev['mine, final']=float(e.mean())
    R[r]=dict(failures={k:int((x!=O).sum()) for k,x in f.items()},log_evidence=ev,cut_failed=[float(x1),float(x4)]); json.dump(R,open(out,'w'),indent=1); np.savez_compressed(out.replace('.json',f'_r{r}.npz'),O=O,**{k:x for k,x in f.items()}); print(S,b,r,'%.0f s, matching part %.0f s'%(time.time()-t,t1),R[r],flush=True)
