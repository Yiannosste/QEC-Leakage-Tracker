"""Compare the prediction errors on real shots with those on shots drawn from the model. innov2.py real.npz sim.npz [top]"""
import sys,numpy as np
R,S=np.load(sys.argv[1]),np.load(sys.argv[2]); top=int(sys.argv[3]) if len(sys.argv)>3 else 25
xyz=np.round(R['xyz'],2); ts=np.round(xyz[:,2]-xyz[:,2].min()).astype(int); r=ts.max(); loc=sorted({tuple(v) for v in xyz[(ts>=3)&(ts<=r-3),:2]}); nl=len(loc); T=np.arange(3,r-3)
ix=np.array([[np.nonzero((xyz[:,:2]==l).all(1)&(ts==t))[0][0] for t in T] for l in loc])
def Z(F):
    X=F['X'].astype(float); P=np.clip(F['P'].astype(float),1e-4,1-1e-4); return (X-P),np.sqrt(P*(1-P))
eR,vR=Z(R); eS,vS=Z(S); nR,nS=len(eR),len(eS)
A,B=eR[:,ix],eS[:,ix]                                     # shots, place, round
print('bias of the prediction per place, real minus model shots, x1000, z');
d=A.mean((0,2))-B.mean((0,2)); se=np.sqrt(A.mean(2).var(0)/nR+B.mean(2).var(0)/nS)
o=np.argsort(-np.abs(d/se)); print('  ',[(tuple(int(q) for q in loc[i]),round(1e3*d[i],1),round(d[i]/se[i],1)) for i in o[:8]])
mA,mB=A-A.mean(0),B-B.mean(0)                             # remove the mean of every detector
sA,sB=np.sqrt((mA**2).mean((0,2))),np.sqrt((mB**2).mean((0,2))); res=[]
tot=[]
for L in range(0,13):
    a0,a1=(mA[:,:,:],mA[:,:,:]) if L==0 else (mA[:,:,:-L],mA[:,:,L:]); b0,b1=(mB,mB) if L==0 else (mB[:,:,:-L],mB[:,:,L:]); k=a0.shape[2]
    CA=np.einsum('sit,sjt->sij',a0,a1,optimize=True)/k; CB=np.einsum('sit,sjt->sij',b0,b1,optimize=True)/k
    cA,cB=CA.mean(0)/np.outer(sA,sA),CB.mean(0)/np.outer(sB,sB); se=np.sqrt(CA.var(0)/nR/np.outer(sA,sA)**2+CB.var(0)/nS/np.outer(sB,sB)**2)
    dd=cA-cB; m=np.triu(np.ones((nl,nl),bool),1) if L==0 else np.ones((nl,nl),bool); z=dd/se; tot.append((L,(z[m]**2).mean(),m.sum(),dd[m].sum(),np.abs(z[m]).max(),np.trace(dd)/nl if L else 0,(dd[m]**2-se[m]**2).sum()))
    for i in range(nl):
        for j in range(nl):
            if m[i,j]: res.append((abs(z[i,j]),L,loc[i],loc[j],cA[i,j],cB[i,j],z[i,j]))
print('lag | mean z^2 over pairs (1 = nothing left) | pairs | sum of extra correlation | largest z | same check | excess corr^2')
for q in tot: print('  %2d  %.2f  %d  %+.2f  %.1f  %+.4f  %.5f'%q)
res.sort(reverse=True); print('strongest: lag, earlier check, later check, real, model, z')
for q in res[:top]: print('  ',q[1],tuple(int(v) for v in q[2]),tuple(int(v) for v in q[3]),'%+.3f %+.3f  z %+.1f'%q[4:])
# whole-shot effects: total prediction error of a shot against its past
for nm,E,F in (('real',mA,R),('model',mB,S)):
    s=E.sum(1); c=np.array([np.mean(s[:,:s.shape[1]-L]*s[:,L:])/np.mean(s**2) for L in range(1,13)]); print(nm,'total error per round: variance over sum of the parts %.3f'%((s**2).mean()/(E**2).sum(1).mean()),'| autocorrelation lag 1..12',np.round(c,3))
