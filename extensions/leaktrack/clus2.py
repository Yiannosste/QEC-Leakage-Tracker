"""Do faults come in groups? Pairs, triples and bigger groups in error histories of real shots against model shots.  clus2.py real.npz model.npz"""
import sys,numpy as np,numba as nb
Z=[np.load(f) for f in sys.argv[1:3]]
@nb.njit(cache=False)
def groups(I,cen,lay,nm,R,rad,H,PC,edges):
    """H[k]: number of faults that have k other faults within rad in the same round; PC[bin,lag]: pairs by distance and lag"""
    n,ns,w=I.shape; u=np.zeros(w,np.int64)
    for i in range(n):
        for s in range(ns):
            c=0
            for q in range(w):
                x=I[i,s,q]
                if x>=0 and x<nm and lay[x]>=2 and lay[x]<=R-5: u[c]=x; c+=1
            for a in range(c):
                k=np.zeros(len(rad),np.int64)
                for b in range(c):
                    if a==b: continue
                    dl=lay[u[b]]-lay[u[a]]; d=np.hypot(cen[u[a],0]-cen[u[b],0],cen[u[a],1]-cen[u[b],1])
                    if dl==0:
                        for g in range(len(rad)):
                            if d<=rad[g]: k[g]+=1
                    if dl>=0 and dl<PC.shape[1] and (dl>0 or a<b):
                        j=np.searchsorted(edges,d,side='right')-1
                        if j<PC.shape[0]: PC[j,dl]+=1
                for g in range(len(rad)): H[g,min(k[g],H.shape[1]-1)]+=1
rad=np.array([1.5,3.,4.5,6.]); edges=np.array([-1.,.1,1.5,2.5,3.7,5.,6.5,8.,10.,20.]); R=[]
for z in Z:
    H=np.zeros((4,9)); PC=np.zeros((9,6)); I=z['I']; groups(I,z['cen'],z['lay'],int(z['nm']),int(z['R']),rad,H,PC,edges); N=I.shape[0]*I.shape[1]; L=z['lay']; ok=(L>=2)&(L<=int(z['R'])-5); f=((I>=0)&(I<int(z['nm']))); g=ok[np.minimum(I,int(z['nm'])-1)]&f; R.append((H/N,PC/N,g.sum()/N,I.shape[0]))
(H,PC,f,n),(H2,PC2,f2,n2)=R; print('faults per history: real %.2f model %.2f, ratio %.3f'%(f,f2,f/f2)); q=(f/f2)
print('pairs of faults, real / model, corrected for the number of faults (by distance and by lag in rounds)'); print('distance   '+' '.join('lag%d          '%l for l in range(6)))
for j in range(9): print('%4.1f-%4.1f '%(max(edges[j],0),edges[j+1] if j<8 else 99),' '.join('%5.3f (%.3f)'%(PC[j,l]/PC2[j,l]/q**2,PC2[j,l]) for l in range(6)))
for g in range(4): print('radius %.1f: share of faults with k others in the same round, real/model: '%rad[g],' '.join('%d: %.3f (%.1e)'%(k,(H[g,k]/f)/(H2[g,k]/f2) if H2[g,k] else np.nan,H2[g,k]/f2) for k in range(9)))
