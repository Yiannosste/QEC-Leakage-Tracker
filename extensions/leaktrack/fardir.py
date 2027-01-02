"""Which far-apart checks fire together, by direction. Only raw detection events, no model, no labels.
fardir.py sample patch rounds shots out.json [cap: million round-shots per file]      (CHIP=wil in the environment for Willow, CHIP=syc for Sycamore)
For every pair of checks: extra coincidences in the same round and one round apart, minus the ones four rounds apart (slow drift). Two wrong answers in the same round give 2 : 1 : 1 (same round : i first : j first)."""
import sys,json; A=sys.argv[1:]; sys.argv=['x']; import os; os.environ['PATCH']=A[1]
from pairx import *; import stim,g72; SY=os.environ.get('CHIP')=='syc'
if SY: import syc; data=syc.data
coords=lambda S,p,b,r:(syc.circuit(p,b,r) if SY else stim.Circuit.from_file(g72.path(S,p,b,r)+'/circuit_noisy_si1000.stim')).get_detector_coordinates()
S,p,rs,n0,out=A[0],A[1],[int(x) for x in A[2].split(',')],int(A[3]),A[4]; cap=float(A[5])*1e6 if len(A)>5 else 2.5e6; tot=0; ch0=None; Z={}
for b in 'XZ':
    for r in rs:
        n=min(n0,int(cap/r)); D=data(S,p,b,r,0,n)[0]; c=coords(S,p,b,r); X=np.array([c[i][:3] for i in range(D.shape[1])]); t=X[:,2].astype(int); T1=max(t)
        ch=sorted({tuple(x[:2]) for x,u in zip(X,t) if 3<=u<=T1-3}); ix={(tuple(x[:2]),u):i for i,(x,u) in enumerate(zip(X,t))}; I=np.array([[ix[(q,u)] for q in ch] for u in range(3,T1-2)]); assert ch0 is None or ch==ch0; ch0=ch; N=len(ch); mu=D[:,I].mean(0) if n*I.size<4e8 else sum(D[a:a+2500][:,I].sum(0) for a in range(0,n,2500))/n; C=np.zeros((3,N,N))
        for a in range(0,n,2500):
            e=D[a:a+2500][:,I].astype(np.float32)-mu.astype(np.float32)
            for k,l in enumerate((0,1,4)): C[k]+=e[:,:e.shape[1]-l].reshape(-1,N).T@e[:,l:].reshape(-1,N)*(len(I)/(len(I)-l))
        w=n*len(I); m=mu.mean(0); q=Z.setdefault('s',[np.zeros((3,N,N)),np.zeros((N,N)),0]); q[0]+=C; q[1]+=w*np.outer(m*(1-m),m*(1-m)); q[2]+=w
C,V,n=Z['s'][0]/Z['s'][2],Z['s'][1]/Z['s'][2],Z['s'][2]; q=np.array(ch0); same=C[0]-(C[2]+C[2].T)/2; nxt=(C[1]+C[1].T-C[2]-C[2].T)/2; se=np.sqrt(V/n); G={}
for i in range(len(q)):
    for j in range(len(q)):
        v=q[j]-q[i]
        if (v[0],v[1])>(0,0): G.setdefault((int(v[0]),int(v[1])),[]).append((i,j))
print(S,p,'million round-shots %.1f'%(n/1e6)); J=[]
for v,L in sorted(G.items(),key=lambda x:np.hypot(*x[0])):
    i,j=np.array(L).T; s=np.sqrt((se[i,j]**2).sum())/len(L); J.append(dict(dx=v[0],dy=v[1],pairs=len(L),same=float(same[i,j].mean()),next=float(nxt[i,j].mean()),se=float(s*1.22)))
for k in range(2,8):
    row=[]
    for v in ((k,-k),(k,k)):
        w=[x for x in J if (x['dx'],x['dy'])==v]
        if w: w=w[0]; row.append('(%+d,%+d) %2d pairs same %7.2f next %6.2f +- %.2f (z %.1f)'%(*v,w['pairs'],1e5*w['same'],1e5*w['next'],1e5*w['se'],w['same']/w['se']))
    if row: print('   per 1e5 rounds: '+'   |   '.join(row))
json.dump(dict(sample=S,patch=p,round_shots=int(n),by_displacement=J,checks=[[int(a) for a in c] for c in ch0],same=np.round(1e5*same,3).tolist(),error=np.round(1e5*1.22*se,3).tolist()),open(out,'w'))
