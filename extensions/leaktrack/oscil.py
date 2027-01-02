"""Do the errors of a run follow a clock? For every pair of detectors of the same round: rate against the round number, and the strongest oscillation in it. Real shots only, no model, no labels.
oscil.py sample patch basis rounds shots [out.pkl]     CHIP=wil for Willow"""
import sys; A=sys.argv[1:]; sys.argv=['x']
import os, numpy as np, stim, g72, pickle
if os.environ.get('CHIP')=='wil': import wilpipe
SY=os.environ.get('CHIP')=='syc'
if SY: import syc
CI=(lambda S,P,b,r:syc.circuit(P,b,r)) if SY else (lambda S,P,b,r:stim.Circuit.from_file(g72.path(S,P,b,r)+'/circuit_noisy_si1000.stim')); SH=(lambda S,P,b,r,lo,hi:syc.shots(S,P,b,r,lo,hi)) if SY else g72.shots
S,P,b=A[:3]; RS=[int(x) for x in A[3].split(',')]; n=int(A[4]); H={}
for r in RS:
    c=CI(S,P,b,r); co=c.get_detector_coordinates(); T=max(int(v[2]) for v in co.values()); D=SH(S,P,b,r,0,n)[0]; L={}
    for k,v in co.items(): L.setdefault(int(v[2]),{})[(round(v[0],2),round(v[1],2))]=k
    keys=sorted(L[2]); m=len(keys); X=np.array(keys); near=[(i,j) for i in range(m) for j in range(i) if np.hypot(*(X[i]-X[j]))<4.6]; I,J=np.array(near).T
    V=np.zeros((T-1,len(near))); W=np.zeros_like(V); F=np.zeros((T-1,m))
    for t in range(1,T):
        s=1.-2*D[:,[L[t][k] for k in keys]].astype(np.float32); e=s.mean(0); C=(s.T@s/len(s))[I,J]; V[t-1]=-np.log(np.clip(e[I]*e[J]/C,1e-9,None))/4; a,c=e[I],e[J]; W[t-1]=((1-a*a)/a**2+(1-c*c)/c**2+(1-C*C)/C**2+2*(C-a*c)/(a*c)-2*(c-a*C)/(a*C)-2*(a-c*C)/(c*C))/len(s)/16; F[t-1]=D[:,[L[t][k] for k in keys]].mean(0)
    H[r]=dict(keys=keys,near=near,V=V,W=W,F=F)
r=max(RS); h=H[r]; V,W=h['V'],h['W']; T=len(V); t=np.arange(1,T+1); fr=np.linspace(0,.5,8*T+1)[8:]; Y=V-V.mean(0); E=np.exp(-2j*np.pi*np.outer(fr,t)); Z=np.abs(E@Y)**2/W.sum(0); k=Z.argmax(0); pk=Z.max(0); keys=h['keys']
print(S,P,b,'rounds',r,'pairs',len(pk),'| pairs with a clear oscillation (power > 20):',int((pk>20).sum()),'| noise level: median best power %.1f'%np.median(pk))
for q in np.argsort(-pk)[:24]:
    i,j=h['near'][q]; amp=2*np.abs(E[k[q]]@Y[:,q])/T; ph=np.angle(E[k[q]]@Y[:,q])
    print(keys[j],keys[i],'dist %.1f'%np.hypot(*(np.array(keys[i])-keys[j])),'mean %.4f amplitude %.4f period %.2f rounds phase %.2f power %.0f'%(V[:,q].mean(),amp,1/fr[k[q]],ph,pk[q]))
s=2*0; e=h['F']; Y=e-e.mean(0); Zf=np.abs(E@Y)**2/(e*(1-e)/n).sum(0); print('single detectors: best power',np.round(np.sort(Zf.max(0))[::-1][:12]),'median %.1f'%np.median(Zf.max(0)))
if len(A)>5: pickle.dump(H,open(A[5],'wb'))
