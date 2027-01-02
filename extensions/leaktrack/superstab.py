"""Do the random kicks of a leaked qubit come in pairs? Correlations between the checks around a qubit while the decoder is sure that it is leaked.
superstab.py sample basis rounds shots [sim]     sim: shots drawn from the learned model (kicks independent) as the control"""
import sys,os; os.environ['SIDE']='0'
from gev import *
S,b,r,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); p='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{p}_{b}_leak_ev.pkl','rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]
D,O,Q=data(S,p,b,r,0,n); a=pr.args(m,r); l,e,c,oc=m.run(D,raw=None,learn=True,occ=True,blind=False,K=1000,dcut=3e-4,delta=3e-5,**a)
oc=np.asarray(oc,float); X=D[:,m.key].astype(np.int8); print('occupancy',oc.shape,'mean leaked qubits',round(oc.sum((1,2)).mean()/r,3))
xyz=np.round(m.xyz,1); pq,prr,pp=m.ip[9],m.ip[10],m.ip[8]; vptr,vlist=m.ip[11],m.ip[12]
col={}                                         # (x,y,t) -> detector
for d in range(m.nd): col[float(xyz[d][0]),float(xyz[d][1]),int(m.xyz[d][2])]=d
occ=oc.sum((0,2)); out=[]
for q in np.argsort(-occ)[:12]:
    nb=set()
    for i in range(m.nd):
        for k in range(pp[i],pp[i+1]):
            if pq[k]==q and prr[k]==5: nb|={(float(xyz[d][0]),float(xyz[d][1])) for d in vlist[vptr[k]:vptr[k+1]]}
    nb=sorted(nb); h=oc[:,q]>.97; ok=np.zeros_like(h)
    for t in range(3,r-3): ok[:,t]=h[:,t-2:t+3].all(1)
    sh,ts=np.nonzero(ok)
    if len(sh)<200: continue
    print('\nqubit',m.ids[q],'inner leaked rounds',len(sh),'checks',nb)
    V={(k,g):X[sh,[col[nb[k]+(t+g,)] for t in ts]] for k in range(len(nb)) for g in (-1,0,1)}
    print('  fires',[round(float(V[k,0].mean()),2) for k in range(len(nb))])
    for g in (0,1):
        for k in range(len(nb)):
            row=[]
            for j in range(len(nb)):
                if g==0 and j<=k: row.append('  .  '); continue
                x,y=V[k,0].astype(float),V[j,g].astype(float); row.append('%+.2f'%np.corrcoef(x,y)[0,1])
            print('  lag',g,'check',k,'with',' '.join(row))
