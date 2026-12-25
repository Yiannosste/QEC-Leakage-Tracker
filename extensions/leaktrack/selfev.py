"""how much structure is missing: evidence of real shots against evidence of shots sampled from the learned model itself"""
import sys,numpy as np,time
from bl import *
def sample(b,a,n,rng,leak=True):
    nd=b.nd; mp=a['mp']; masks=[sum(1<<x for x in D)|(o<<nd) for D,o,_ in b.mech]; F=rng.random((n,len(mp)))<mp; V=[0]*n
    for s,m in zip(*np.nonzero(F)): V[s]^=masks[m]
    if leak:
        L=np.zeros((n,b.nq,b.R),bool)
        for r in range(b.R):
            u=rng.random((n,b.nq)); prev=L[:,:,r-1] if r else np.zeros((n,b.nq),bool); L[:,:,r]=np.where(prev,u>=a['pD'][:,r],u<a['pB'][:,r])
        pp,pq,pr=b.ip[8],b.ip[9],b.ip[10]; vp,vl,vo=b.ip[11],b.ip[12],b.ip[13]; vm=[sum(1<<int(d) for d in vl[vp[p]:vp[p+1]])|(int(vo[p])<<nd) for p in range(b.np)]
        for i in range(nd):
            for p in range(pp[i],pp[i+1]):
                sh=np.nonzero(L[:,pq[p],pr[p]])[0]; u=rng.random(len(sh))
                for s,x in zip(sh,u):
                    c=V[s]>>i&1
                    if (x<a['T'][p,c,1])!=c: V[s]^=vm[p]
    D=np.zeros((n,nd),np.uint8); O=np.zeros(n,bool); inv=np.empty(nd,int); inv[b.key]=np.arange(nd)
    for s,v in enumerate(V):
        O[s]=v>>nd&1
        while v&((1<<nd)-1): l=(v&-v).bit_length()-1; D[s,l]=1; v&=v-1
    return D[:,inv],O
if __name__=='__main__':
    patch,basis=sys.argv[1],sys.argv[2]; RS=[6,12,20,30]; M={r:model(patch,basis,r) for r in RS}; sts={'Z':('0','1'),'X':('plus','minus')}[basis]; kw=dict(K=1000,dcut=1e-4,delta=1e-5); rng=np.random.default_rng(5)
    for mode in ('blind','leak'):
        pr=Params(M).load(f'bcache/{patch}_{basis}_{mode}.npz')
        for r in (12,30):
            b=M[r]; a=pr.args(b,r); R=[shots(patch,s,r) for s in sts]; D=np.concatenate([x[0][1536:2048] for x in R]); O=np.concatenate([x[1][1536:2048] for x in R]); l,e=b.run(D,blind=mode=='blind',**kw,**a); Ds,Os=sample(b,a,1024,rng,mode=='leak'); l2,e2=b.run(Ds,blind=mode=='blind',**kw,**a)
            print(patch,mode,'r',r,'real ev %.2f sd %.2f fails %d exp %.0f det %.4f'%(e.mean(),e.std(),((l>0)!=O).sum(),(1/(1+np.exp(np.abs(l)))).sum(),D.mean()),'| model shots ev %.2f sd %.2f fails %d exp %.0f det %.4f'%(e2.mean(),e2.std(),((l2>0)!=Os).sum(),(1/(1+np.exp(np.abs(l2)))).sum(),Ds.mean()),flush=True)
