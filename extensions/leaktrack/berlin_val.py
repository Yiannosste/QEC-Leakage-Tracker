"""validation of a model at given beam levels, answers saved. berlin_val.py patch model.pkl tag "cut:K:until,..." n thr [leak]"""
from berlin import *
P,f,tag,lv,n,thr=sys.argv[1:7]; n,thr=int(n),int(thr); blind=len(sys.argv)>7 and sys.argv[7]=='0'; lv=[tuple(float(y) for y in x.split(':')) for x in lv.split(',')]; lv=[(a,int(b),c) for a,b,c in lv]
z=pickle.load(open(f,'rb')); cl=classes(P); r={}; out={}; t=time.time()
for T in (5,10,20,30,50):
    m=model(P,T,cl,z.get('extra',{}),z['q']); pr=Par({T:m}).load(z); D,O=shots(P,T,'val'); ix=np.linspace(0,len(D)-1,min(n,len(D))).astype(int)
    l,e=decode(m,pr.args(m),D[ix],blind,levels=lv,thr=thr); out[f'l{T}']=l.astype(np.float32); out[f'o{T}']=O[ix]; r[T]=int(((l>0)!=O[ix]).sum())
np.savez_compressed(f'berlin/val_{tag}.npz',**out); print(tag,r,sum(r.values()),'%.0f s'%(time.time()-t),flush=True)
