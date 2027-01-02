"""two-point correlations of the detectors, real shots against shots drawn from the learned model, averaged over the bulk rounds. corr2.py fit.pkl r shots"""
import sys; from gev import *; from fsamp import fsample; from selfev import sample
f,r,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(3)
if len(sys.argv)>4: # check of the fast sampler against the slow one
    a2=dict(a); T=np.asarray(a['T']); a2['T']=T if T.ndim==3 else T[:,0]; D1,O1=sample(m,a2,1500,rng,mode=='leak'); D2,O2=fsample(m,a,1500,rng,mode=='leak'); d=D1.mean(0)-D2.mean(0); s=np.sqrt((D1.var(0)+D2.var(0))/1500); print('sampler check: mean rates %.5f %.5f, chi2 per detector %.3f, var/mean %.3f %.3f'%(D1.mean(),D2.mean(),((d/s)**2).mean(),D1.sum(1).var()/D1.sum(1).mean(),D2.sum(1).astype(float).var()/D2.sum(1).mean()),flush=True)
t=time.time(); Ds,Os=fsample(m,a,n,rng,mode=='leak'); print('sampled',n,'shots in %.0f s'%(time.time()-t),flush=True); D,O,Q=data(S,p,b,r,0,min(n,25000)); D=D[:,m.key]; Ds=Ds[:,m.key]; X=m.xyz; ts=np.unique(X[:,2]); loc=[l for l in sorted(set(map(tuple,X[:,:2]))) if ((X[:,:2]==l).all(1)).sum()>=len(ts)-2]; ix=np.array([[np.nonzero((X[:,0]==l[0])&(X[:,1]==l[1])&(X[:,2]==t))[0][0] for t in ts[1:-1]] for l in loc]); nl=len(loc)
Z={}
for k,Y in (('real',D),('model',Ds)):
    C=Y[:,ix.ravel()].reshape(len(Y),nl,-1).astype(np.float32); C-=C.mean(0); Z[k]={}
    for L in range(0,11):
        A,B=(C,C) if L==0 else (C[:,:,:-L],C[:,:,L:]); # per block of shots, for the error bar
        g=[np.einsum('sat,sbt->ab',A[i::10],B[i::10],optimize=True)/A[i::10].shape[0]/A.shape[2] for i in range(10)]; Z[k][L]=(np.mean(g,0),np.std(g,0)/np.sqrt(10))
loc=np.array(loc); dist=np.sqrt(((loc[:,None]-loc[None])**2).sum(-1)); np.savez(f'gcache/corr2_{nm}_{r}.npz',loc=loc,**{f'{k}{L}':np.stack(Z[k][L]) for k in Z for L in Z[k]})
print('covariance summed over all pairs of checks, times 1000: lag, real, model, difference, error;  then split by distance (same check, touching, further)')
for L in range(11):
    (g,s),(h,u)=Z['real'][L],Z['model'][L]; e=np.sqrt(s**2+u**2); q=np.ones_like(g) if L else np.triu(np.ones_like(g),1); o='%2d  %.2f %.2f  %+.2f +- %.2f  |'%(L,1e3*(g*q).sum(),1e3*(h*q).sum(),1e3*((g-h)*q).sum(),1e3*np.sqrt((e**2*q).sum()))
    for lab,mk in (('same',dist<.1),('near',(dist>.1)&(dist<3)),('far',dist>=3)): o+=' %s %.2f %.2f |'%(lab,1e3*(g*q)[mk].sum(),1e3*(h*q)[mk].sum())
    print(o)
rows=[]
for L in range(11):
    (g,s),(h,u)=Z['real'][L],Z['model'][L]; e=np.sqrt(s**2+u**2)
    for i in range(nl):
        for j in range(nl):
            if L==0 and j<=i: continue
            rows.append(((g-h)[i,j],((g-h)/e)[i,j],L,tuple(loc[i].astype(int).tolist()),tuple(loc[j].astype(int).tolist()),g[i,j],h[i,j]))
rows.sort(key=lambda x:-abs(x[0])); print('largest differences: lag, check, check, real, model (x1000), z')
for x in rows[:40]: print('  ',x[2],x[3],x[4],'%.3f %.3f  z %.1f'%(1e3*x[5],1e3*x[6],x[1]))
