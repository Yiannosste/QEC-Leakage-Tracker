"""extra correlation of the prediction errors (real minus model) by displacement vector and kind of check. vecs.py real.npz sim.npz [more pairs of files]"""
import sys,numpy as np; from halo5 import load,cor
(Ea,u),(Eb,_)=load(sys.argv[1]),load(sys.argv[2]); U=len(u); ix={k:i for i,k in enumerate(u)}; res=[]
for lag in (0,1,2):
    (A,na),(B,nb)=cor(Ea,lag),cor(Eb,lag); D=A-B; se=np.sqrt(1/na+1/nb); g={}
    for i,p in enumerate(u):
        for j,q in enumerate(u):
            v=(q[0]-p[0],q[1]-p[1])
            if lag==0 and (v<=(0,0)): continue
            if np.hypot(*v)<=4.3: g.setdefault((p[0]%2,v),[]).append((D[i,j],A[i,j],B[i,j]))
    for (k,v),x in g.items(): x=np.array(x); res.append((x[:,0].mean()/se*np.sqrt(len(x)),lag,'even' if k==0 else 'odd',v,len(x),x[:,0].mean(),x[:,1].mean(),x[:,2].mean()))
print('z | lag | kind of the first check | step to the second check | pairs | extra | real | model (correlation x1000)')
for x in sorted(res,key=lambda x:-abs(x[0]))[:46]: print('  %+5.1f  lag %d  %-4s %-8s n %2d  extra %+.2f  real %+.2f  model %+.2f'%(x[0],x[1],x[2],x[3],x[4],1e3*x[5],1e3*x[6],1e3*x[7]))
