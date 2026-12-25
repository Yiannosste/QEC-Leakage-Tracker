"""Do far apart checks get noisy together? Lagged covariance of checks that share no qubit, straight from the data (local noise gives zero). First half of the shots only.
far.py g72 sample patch basis r | wil patch basis r | syc basis r | bos patch state r"""
import os; os.environ['SIDE']='1'
import sys,numpy as np; A=sys.argv[1:]; sys.argv=['x']
if A[0]=='g72':
    from s72 import *; m=model5(A[1],A[2],A[3],int(A[4])); D=data(A[1],A[2],A[3],int(A[4]),0,25000)[0][:,m.key]; X=m.xyz
elif A[0]=='wil':
    import stim; W=os.environ.get('WILLOW_ROOT',os.environ.get('WILLOW_ROOT','google_105Q_surface_code_d3_d5_d7'))+'/%s/%s/r%02d'%(A[1],A[2],int(A[3])); c=stim.Circuit.from_file(W+'/circuit_noisy_si1000.stim'); n=c.num_detectors; q=c.get_detector_coordinates(); X=np.array([q[i][:3] for i in range(n)]); D=np.unpackbits(np.fromfile(W+'/detection_events.b8',np.uint8).reshape(50000,-1),axis=1,bitorder='little')[:25000,:n]
elif A[0]=='syc':
    import sycpipe as s; s.g72.RSG=[int(A[3])]; m=s.s72.model5('syc_even',A[1],A[2],int(A[3])); D=s.s72.data('syc_even',A[1],A[2],int(A[3]),0,20000)[0][:,m.key]; X=m.xyz
elif A[0]=='bos':
    from bl import *; m=model(A[1],{'0':'Z','1':'Z'}.get(A[2],'X'),int(A[3])); D=shots(A[1],A[2],int(A[3]))[0][:2048][:,m.key]; X=m.xyz
X=np.asarray(X)[:,:3]; ts=np.unique(X[:,2]); pos={tuple(np.round(x,3)):i for i,x in enumerate(X)}; loc=[l for l in sorted(set(map(tuple,np.round(X[:,:2],3)))) if all((l[0],l[1],round(float(t),3)) in pos for t in ts[1:-1])]; ix=np.array([[pos[l[0],l[1],round(float(t),3)] for t in ts[1:-1]] for l in loc]); nl=len(loc); L_=np.array(loc); dist=np.sqrt(((L_[:,None]-L_[None])**2).sum(-1)); far=dist>=2.9
C=D[:,ix.ravel()].reshape(len(D),nl,-1).astype(np.float32); C-=C.mean(0); G={}; E={}
for L in range(0,13):
    P,Q=(C,C) if L==0 else (C[:,:,:-L],C[:,:,L:]); g=[np.einsum('sat,sbt->ab',P[i::10],Q[i::10],optimize=True)/P[i::10].shape[0]/P.shape[2] for i in range(10)]; G[L]=np.mean(g,0); E[L]=np.std(g,0)/np.sqrt(10)
print(' '.join(A),'shots',len(D),'checks',nl,'far pairs',int(far.sum()/2)); print('mean covariance of far pairs x1000, lag 0..12:',' '.join('%.3f'%(1e3*G[L][far].mean()) for L in G),'| error about %.3f'%(1e3*np.sqrt((E[2][far]**2).sum())/far.sum()))
S=sum(G[L] for L in (1,2,3,4)); S=(S+S.T)/2*far; w,v=np.linalg.eigh(S); o=np.argsort(-w); er=1e3*np.sqrt(sum((E[L]**2)[far].mean() for L in (1,2,3,4))/2)
print('eigenvalues (x1000)',np.round(1e3*w[o][:6],1),'error per entry %.2f'%er)
for k in o[:3]: u=v[:,k]*np.sign(v[np.abs(v[:,k]).argmax(),k]); q=np.argsort(-np.abs(u))[:10]; print('  %.1f'%(1e3*w[k]),' '.join('(%g,%g) %.2f'%(*loc[i],u[i]) for i in q))
r=[]
for L in (1,2,3): 
    for i,j in zip(*np.nonzero(far)): r.append((1e3*G[L][i,j],L,loc[i],loc[j],G[L][i,j]/E[L][i,j]))
r.sort(key=lambda x:-x[0]); print('  largest:',' | '.join('lag %d (%g,%g)>(%g,%g) %.1f z%.0f'%(x[1],*x[2],*x[3],x[0],x[4]) for x in r[:12]))
