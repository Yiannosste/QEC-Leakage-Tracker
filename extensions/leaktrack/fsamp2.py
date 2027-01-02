"""sampler of the learned model, with leaks that are handed over from one (virtual) qubit to another (matrix H, as in the decoder)"""
import numpy as np
def fsample2(b,a,n,rng,H=None):
    nd=b.nd; W=nd//64+1; mp=np.asarray(a['mp']); V=np.zeros((n,W),np.uint64); H=a.get('H') if H is None else H
    def mask(D,o):
        v=np.zeros(W,np.uint64)
        for x in D: v[x>>6]^=np.uint64(1)<<np.uint64(x&63)
        if o: v[nd>>6]^=np.uint64(1)<<np.uint64(nd&63)
        return v
    for j,(D,o,_) in enumerate(b.mech):
        k=rng.binomial(n,mp[j])
        if k: s=rng.choice(n,k,replace=False,shuffle=False); V[s]^=mask(D,o)
    T=np.asarray(a['T']); T=T if T.ndim==3 else T[:,0]; L=np.zeros((n,b.nq,b.R),bool); src=[(int(x),int(y),H[x,y]) for x,y in zip(*np.nonzero(H))] if H is not None else []
    for r in range(b.R):
        u=rng.random((n,b.nq)); prev=L[:,:,r-1] if r else np.zeros((n,b.nq),bool); st=np.ones((n,b.nq))
        if r:
            for x,y,h in src: st[:,y]*=np.where(prev[:,x],1-h,1.)
        pb=np.where(a['pB'][:,r]>0,1-(1-a['pB'][:,r])*st,0); L[:,:,r]=np.where(prev,u>=a['pD'][:,r],u<pb)
    pp,pq,pr=b.ip[8],b.ip[9],b.ip[10]; vp,vl,vo=b.ip[11],b.ip[12],b.ip[13]
    for i in range(nd):
        for p in range(pp[i],pp[i+1]):
            sh=np.nonzero(L[:,pq[p],pr[p]])[0]
            if len(sh): c=((V[sh,i>>6]>>np.uint64(i&63))&np.uint64(1)).astype(int); f=(rng.random(len(sh))<T[p,c,1])!=c.astype(bool); V[sh[f]]^=mask([int(d) for d in vl[vp[p]:vp[p+1]]],int(vo[p]))
    B=np.unpackbits(V.view(np.uint8).reshape(n,-1),axis=1,bitorder='little'); inv=np.empty(nd,int); inv[b.key]=np.arange(nd); return B[:,:nd][:,inv],B[:,nd].astype(bool)
