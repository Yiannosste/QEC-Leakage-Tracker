"""footprint of a leak: how much more often does every check fire while a given qubit is (probably) leaked, real shots against model shots. foot.py fit.pkl r shots"""
import sys; from gev import *; from fsamp import fsample
f,r,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(11)
Ds,Os=fsample(m,a,n,rng,True); D,O,Q=data(S,p,b,r,0,n); c=stim.Circuit.from_file(path(S,p,b,10)+'/circuit_noisy_si1000.stim').get_final_qubit_coordinates(); P=np.array([[int(v) for v in c[int(i)]] for i in m.ids])
X=m.xyz; ts=np.unique(X[:,2]); pos={tuple(x[:3]):i for i,x in enumerate(X)}; loc=[l for l in sorted(set(map(tuple,X[:,:2]))) if all((l[0],l[1],t) in pos for t in ts[1:-1])]; ix=np.array([[pos[l[0],l[1],t] for t in ts[1:-1]] for l in loc]); R_=len(ts)-2; res={}
for name,Y in (('real',D),('model',Ds)):
    F=0; W=0; F0=0; W0=0
    for i in range(0,n,1000):
        z=as6(m).run(Y[i:i+1000],K=1000,dcut=1e-3,delta=1e-4,flo=1e-3,learn=True,occ=True,**a); oc=z[3][:,:,1:1+R_].astype(np.float32); C=Y[i:i+1000][:,m.key[ix.ravel()]].reshape(-1,len(loc),R_).astype(np.float32)
        F=F+np.einsum('sqt,sct->qc',oc,C); W=W+oc.sum((0,2)); F0=F0+np.einsum('sqt,sct->qc',1-oc,C); W0=W0+(1-oc).sum((0,2))
    res[name]=(F/np.maximum(W,1e-9)[:,None]-F0/W0[:,None],W); print(name,'done',flush=True)
np.savez(f'gcache/foot_{nm}_{r}.npz',P=P,loc=np.array(loc),**{f'{k}_{x}':v for k in res for x,v in zip('fw',res[k])})
o=np.argsort(-res['real'][1])[:12]
for q in o:
    x,y=res['real'][0][q],res['model'][0][q]; d=x-y; k=np.argsort(-np.abs(d))[:7]; nb=[j for j,l in enumerate(loc) if abs(l[0]-P[q][0])+abs(l[1]-P[q][1])==1]
    print('qubit',tuple(P[q].tolist()),'leaked rounds %.0f'%res['real'][1][q],'neighbours real/model',' '.join('(%g,%g) %.2f/%.2f'%(*loc[j],x[j],y[j]) for j in nb),'| largest extra',' '.join('(%g,%g) %+.2f'%(*loc[j],d[j]) for j in k))
