"""Is something missing at the start or at the end of a run? Pair correlations of the detectors in the first and last layers, real shots against the learned model.
bound.py sample basis model.pkl rounds shots  -> table, pooled over the round counts"""
import sys; A=sys.argv[1:]; sys.argv=['x']
from pairx import *
S,b,f=A[0],A[1],A[2]; rs=[int(x) for x in A[3].split(',')]; n=int(A[4]); fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_=loadany(S,b,rs,z,fit); R={}; SG={}
for r in rs:
    m=M[r]; D,O,_q=data(S,P,b,r,0,n); E=D[:,m.key]; X=m.xyz; T=int(X[:,2].max()); p=pv.o.p[pv.o.ix[r],0]; s=1.-2*E.astype(np.float32); e=s.mean(0)
    lay={i:(('s',int(X[i,2])) if X[i,2]<=1 else ('e',int(T-X[i,2]))) for i in range(m.nd) if X[i,2]<=1 or X[i,2]>=T-1}; I=sorted(lay); nm={i:(lay[i][0],lay[i][1],round(float(X[i,0]),2),round(float(X[i,1]),2)) for i in I}; st=set(I); mod={}; one={}
    for j,(d,o,_p) in enumerate(m.mech):
        q=[i for i in d if i in st]
        for a in range(len(q)):
            one[q[a]]=one.get(q[a],0)+p[j]
            for c in range(a): k=tuple(sorted((q[a],q[c]))); mod[k]=mod.get(k,0)+p[j]
    C=s[:,I].T@s[:,I]/len(s)
    for a in range(len(I)):
        for c in range(a):
            i,j=I[c],I[a]
            if lay[i][0]!=lay[j][0]: continue
            x=e[i]*e[j]/C[c,a]
            if x<=0: continue
            v=-np.log(x)/4; er=np.sqrt(max(1-C[c,a]**2,1e-9)/len(s))/4/abs(C[c,a]); k=tuple(sorted((nm[i],nm[j]))); R.setdefault(k,[]).append((v,er,mod.get((min(i,j),max(i,j)),0)))
L=[(k,np.mean([x[0] for x in v]),np.sqrt(np.sum([x[1]**2 for x in v]))/len(v),np.mean([x[2] for x in v]),len(v)) for k,v in R.items()]
print(S,b,'pairs',len(L),'rounds',rs)
for w in ('s','e'):
    for (la,lb) in ((0,0),(0,1),(1,1)):
        Q=[x for x in L if x[0][0][0]==w and tuple(sorted((x[0][0][1],x[0][1][1])))==(la,lb)]
        if not Q: continue
        zz=np.array([(v-m)/e for k,v,e,m,_ in Q]); print('\n%s layers %d-%d: pairs %d, z rms %.2f, excess sum %.4f, real sum %.4f model sum %.4f'%(w,la,lb,len(Q),np.sqrt((zz**2).mean()),sum(v-m for k,v,e,m,_ in Q),sum(v for k,v,e,m,_ in Q),sum(m for k,v,e,m,_ in Q)))
        for k,v,e,m,nn in sorted(Q,key=lambda x:-abs(x[1]-x[3])/x[2])[:9]: print('   %s %s real %.4f +- %.4f model %.4f excess %+.4f z %.1f'%(k[0],k[1],v,e,m,v-m,(v-m)/e))
