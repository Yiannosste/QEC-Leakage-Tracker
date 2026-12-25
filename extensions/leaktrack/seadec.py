"""Does it help to tell the decoder about the sea of weak pairs? Real shots, r=10, plain model against the same model plus one tiny rate per group of pairs
(rate = what EM found on real shots minus what it found on the model's own shots). seadec.py first last scale out.npz"""
import sys; from gev import *; from vq import cas
lo,hi,sc,out=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; S,b,P,r='sample_11','X','d5_at_q5_5',10; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); pr0,M0=restore(S,P,b,fit,[r]); m0=M0[r]; c=stim.Circuit.from_file(path(S,P,b,r)+'/circuit_noisy_si1000.stim'); D,O,_=data(S,P,b,r,lo,hi)
t=time.time(); l0,e0=cascade(as6(m0),D,None,pr0.args(m0,r),False,flo=1e-3)[:2]; f0=(l0>0)!=O; print('plain',int(f0.sum()),'of',len(D),'evidence %.4f'%e0.mean(),'%.0f s'%(time.time()-t),flush=True)
z,y=[pickle.load(open(f'innov/sea_x1_{w}.pkl','rb')) for w in ('real','null')]; g={}
for q,s in ((z,1),(y,-1)):
    for k,p,x in zip(q['names'],q['p'].mean(1),q['isx']):
        if x: a=g.setdefault(q['grp'][k],[0,0,0]); a[0 if s>0 else 1]+=p; a[2]+=s>0
rate={k:max(a[0]-a[1],0)/a[2] for k,a in g.items()}; print({k:'%.1e'%v for k,v in rate.items()})
C=candidates2(c,m0,3.7); ME=extend5(m0,[(D_,o) for D_,o,d in C]); pr=merge(P5({r:ME},False),pr0); n=0
for k,i in pr.ci.items():
    if k in z['grp']: pr.p[i]=max(sc*rate[z['grp'][k]],1e-9); n+=1
a=pr.args(ME,r); mp=np.asarray(a['mp']); print('classes',n,'events per round %.4f, plain %.4f'%(mp.sum()/r,np.asarray(pr0.args(m0,r)['mp']).sum()/r),flush=True); m=as6(ME); l=[];e=[]
for i in range(0,len(D),500): t=time.time(); x,v=cas(m,D[i:i+500],a); l.append(x); e.append(v); L=np.concatenate(l); E=np.concatenate(e); k=len(L); f=(L>0)!=O[:k]; print('with sea',int(f.sum()),'plain',int(f0[:k].sum()),'of',k,'fixed',int((f0[:k]&~f).sum()),'broken',int((f&~f0[:k]).sum()),'evidence %+.4f +- %.4f'%((E-e0[:k]).mean(),(E-e0[:k]).std()/k**.5),'%.0f s'%(time.time()-t),flush=True); np.savez(out,l=L,e=E,l0=l0[:k],e0=e0[:k],o=O[:k])
