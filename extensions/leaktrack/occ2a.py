import numpy as np,sys
z=np.load(sys.argv[1]); P=z['P']; n=len(z['real_l']); R={k:{x:z[f'{k}_{x}'] for x in ('l','e','oc','cnt','w')} for k in ('real','model')}
print('shots',n); b=np.quantile(R['model']['cnt'],[0,.2,.4,.6,.8,.9,.95,.99,1]); b[0]=0; b[-1]=1e9
print('detections  share of shots real / model   failures real / model')
for lo,hi in zip(b[:-1],b[1:]):
    s=[]; 
    for k in R: m=(R[k]['cnt']>=lo)&(R[k]['cnt']<hi); s.append((m.mean(),R[k]['w'][m].mean() if m.any() else 0,R[k]['w'][m].sum()))
    print('  %4d-%4d   %.3f %.3f    %.3f %.3f   (%d, %d)'%(lo,min(hi,999),s[0][0],s[1][0],s[0][1],s[1][1],s[0][2],s[1][2]))
print('leaked qubit-rounds per shot: share real / model, failure rate real / model'); 
for lo,hi in ((0,.3),(.3,1),(1,2),(2,4),(4,8),(8,16),(16,32),(32,999)):
    s=[]
    for k in R: t=R[k]['oc'].sum((1,2)); m=(t>=lo)&(t<hi); s.append((m.mean(),R[k]['w'][m].mean() if m.any() else 0,R[k]['w'][m].sum()))
    print('  %5.1f-%5.1f  %.3f %.3f    %.3f %.3f  (%d, %d)'%(lo,hi,s[0][0],s[1][0],s[0][1],s[1][1],s[0][2],s[1][2]))
# number of qubits that were probably leaked at some point
for k in R: q=(R[k]['oc'].max(2)>.5).sum(1); print(k,'qubits with a clear leak per shot',np.bincount(q,minlength=6)[:7]/n,'mean %.3f var %.3f'%(q.mean(),q.var()))
# per qubit occupancy and pairs leaked at the same time, against independence
for k in R:
    oc=R[k]['oc']; f=oc.mean((0,2)); C=np.einsum('sqr,spr->qp',oc,oc)/oc.shape[0]/oc.shape[2]; E=np.outer(f,f); d2=((P[:,None]-P[None])**2).sum(-1); s=[]
    for lab,m in (('CZ partners',d2==2),('2 apart',(d2==4)|(d2==8)),('further',d2>8)): s.append('%s %.2f (sum %.4f)'%(lab,C[m].sum()/E[m].sum(),C[m].sum()/2))
    print(k,'pairs leaked together against independent:',' | '.join(s)); R[k]['f']=f; R[k]['C']=C
o=np.argsort(-R['real']['f'])[:10]; print('occupancy per qubit real/model',[(tuple(P[i].tolist()),round(float(R['real']['f'][i]),3),round(float(R['model']['f'][i]),3)) for i in o])
ex=R['real']['C']-R['model']['C']; iu=np.triu_indices(len(P),1); o=np.argsort(-ex[iu])[:8]; print('pairs with the largest excess',[(tuple(P[iu[0][j]].tolist()),tuple(P[iu[1][j]].tolist()),round(float(R['real']['C'][iu][j]),4),round(float(R['model']['C'][iu][j]),4)) for j in o])
# evidence: where is the gap?
for k in R: print(k,'evidence quantiles',np.round(np.quantile(R[k]['e'],[.01,.05,.25,.5,.75,.95]),1))
