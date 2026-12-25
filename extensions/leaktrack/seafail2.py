"""Do the weak pairs explain why real shots fail more often than the model's own shots? Shots drawn from the model with the pairs that EM found on real shots,
and from the model with the pairs that the same EM found on the model's own shots (zero level). Both decoded with the plain model, as the real shots. seafail.py shots"""
import sys; from gev import *; from fsamp2 import fsample2
n=int(sys.argv[1]); S,b,P,r='sample_11','X','d5_at_q5_5',10; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); pr0,M0=restore(S,P,b,fit,[r]); m0=M0[r]; m,a=as6(m0),pr0.args(m0,r); c=stim.Circuit.from_file(path(S,P,b,r)+'/circuit_noisy_si1000.stim')
def dec(D): return cascade(m,D,None,a,False,flo=1e-3)[:2]
def show(k,D,O): t=time.time(); l,e=dec(D); f=(l>0)!=O; print('%-34s shots %d failures %d (%.2f %%) claimed %.2f %% detections %.4f evidence %.3f'%(k,len(D),f.sum(),100*f.mean(),100*(1/(1+np.exp(np.abs(l)))).mean(),D.mean(),e.mean()),'%.0f s'%(time.time()-t),flush=True); return f
D,O=fsample2(m0,a,n,np.random.default_rng(11)); show('model alone',D,O)
C=candidates2(c,m0,3.7); ME=extend5(m0,[(D,o) for D,o,d in C]); mE=None
for w in ('null','real'):
    z=pickle.load(open(f'innov/sea_x1_{w}.pkl','rb')); pr=P5({r:ME},False); ic={k:i for i,k in enumerate(z['names'])}; ik={tuple(k) if isinstance(k,list) else k:i for i,k in enumerate(z['ki'])}
    for k,i in pr.ci.items(): pr.p[i]=z['p'][ic[k]]
    for k,i in pr.ki.items(): pr.t[i]=z['t'][ik[k]]
    pr.b0,pr.b,pr.d=z['b0'].copy(),z['b'].copy(),z['d'].copy(); A=pr.args(ME,r); mp=np.asarray(A['mp']); print(w,'events per round %.3f'%(mp.sum()/r),flush=True)
    for s0 in (2,3): D,O=fsample2(ME,A,n,np.random.default_rng(s0)); show(f'drawn from the fit with pairs on {w}',D,O)
