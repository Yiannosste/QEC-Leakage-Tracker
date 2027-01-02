"""what are the found pairs made of? Every pattern gets its most frequent split into two faults (from the sampled histories), then the learned rates are added up per kind.
pairkinds.py tag prefix_X.pkl prefix_Z.pkl"""
import sys,pickle,glob,numpy as np; from collections import defaultdict
tag,fx,fz=sys.argv[1:4]
def kind(k):
    k=[tuple(int(v) for v in x) for x in k]
    if len(k)==2 and k[0][:2]==k[1][:2]: return 'readout'
    ts={t for _,_,t in k}
    return 'data, same round' if len(ts)==1 else 'data, during a round'
S={}
for b in 'XZ':
    for f in glob.glob(f'cooc/{tag}_{b}_real_r*.npz'):
        z=np.load(f); nm=pickle.load(open(f.replace('.npz','.names'),'rb')); C=z['C']*int(z['n'])
        for i,j,d in zip(*np.nonzero(C>0)):
            s=set(nm[i][0])
            for (x,y,t) in nm[j][0]: s^={(x,y,t+int(d))}
            if s: l=min(t for _,_,t in s); k=tuple(sorted((x,y,t-l) for x,y,t in s)); u=S.setdefault(k,{}); u[(nm[i][0],nm[j][0],int(d))]=u.get((nm[i][0],nm[j][0],int(d)),0)+C[i,j,d]
R={}
for b,f in (('X',fx),('Z',fz)):
    z=pickle.load(open(f,'rb')); 
    for i,k in enumerate(z['ci']):
        if z['isx'][i]: R.setdefault(tuple((int(a),int(c),int(t)) for a,c,t in k[2]),{})[b]=float(np.ravel(z['p'][i])[0])
T=defaultdict(lambda:[0,0.,0.]); ds=defaultdict(float)
for k,v in R.items():
    if k not in S: continue
    (a,b,d),_=max(S[k].items(),key=lambda x:x[1]); ka,kb=sorted((kind(a),kind(b))); u=T[ka+' + '+kb,'same round' if d==0 else 'next round']; m=(v.get('X',0)+v.get('Z',0))/2; u[0]+=1; u[1]+=m
    ca=np.mean([x[:2] for x in a],0); cb=np.mean([x[:2] for x in b],0); ds[round(float(np.hypot(*(ca-cb))),1),d]+=m
tot=sum(u[1] for u in T.values()); print('total rate per round %.4f in %d patterns'%(tot,sum(u[0] for u in T.values())))
for k,u in sorted(T.items(),key=lambda x:-x[1][1]): print('  %-55s %-11s patterns %4d rate %.5f (%.0f %%)'%(*k,u[0],u[1],100*u[1]/tot))
print('by distance and lag:'); [print('   distance %.1f lag %d: %.5f'%(*k,v)) for k,v in sorted(ds.items()) if v>3e-4]
