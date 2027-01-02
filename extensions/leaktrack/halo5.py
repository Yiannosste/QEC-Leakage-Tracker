"""extra correlation of the prediction errors (real minus model) against the distance of the two checks, lag by lag. halo5.py real.npz sim.npz"""
import sys,numpy as np
def load(f):
    z=np.load(f); X=z['X'].astype(np.float32); P=z['P']; xyz=z['xyz']; t=xyz[:,2]; t=np.round(t-t.min()).astype(int); pos=[(int(round(q[0])),int(round(q[1]))) for q in xyz]; u=sorted(set(pos)); T=t.max()+1; E=np.full((len(X),T,len(u)),np.nan,np.float32); ix={k:i for i,k in enumerate(u)}
    e=X-P
    for j in range(X.shape[1]): E[:,t[j],ix[pos[j]]]=e[:,j]
    return E,u
def cor(E,lag,a=2,b=2):
    n,T,U=E.shape; C=np.zeros((U,U)); W=0; A=E[:,a:T-b]; m=np.nanmean(A,(0,1)); s=np.nanstd(A,(0,1)); A=np.nan_to_num((A-m)/s); T2=A.shape[1]; X=A[:,:T2-lag].reshape(-1,U); Y=A[:,lag:].reshape(-1,U); return X.T@Y/len(X),len(X)
if __name__=="__main__":
  (Ea,u),(Eb,_)=load(sys.argv[1]),load(sys.argv[2]); U=len(u); p=np.array(u,float); d=np.hypot(p[:,None,0]-p[None,:,0],p[:,None,1]-p[None,:,1]); ty=(p[:,0].astype(int)%2); same=ty[:,None]==ty[None,:]; ds=np.array([0,1.5,2.1,2.9,4.1,5.1,6.5,12])
  print('extra correlation x1000, mean over pairs (error of the mean); same kind of check | other kind; columns = distance bins',[('%.1f-%.1f'%(x,y)) for x,y in zip(ds[:-1],ds[1:])])
  for lag in (0,1,2,3,4,5,6,8,10):
      (A,na),(B,nb)=cor(Ea,lag),cor(Eb,lag); D=A-B; se=np.sqrt(1/na+1/nb); o=[]
      for S in (same,~same):
          for x,y in zip(ds[:-1],ds[1:]):
              m=S&(d>=x)&(d<y); 
              if lag==0: m=m&(np.arange(U)[:,None]<np.arange(U)[None,:])
              k=m.sum(); o.append('%+.2f(%.2f)'%(1e3*D[m].mean(),1e3*se/np.sqrt(k)) if k else '   .   ')
          o.append('|')
      print('lag',lag,' '.join(o))
  