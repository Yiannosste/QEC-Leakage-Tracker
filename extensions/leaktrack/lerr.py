"""Where and how does the decoder fail? For every failing shot: error histories that lead to the true logical value against histories that lead to the wrong one. The faults that differ show the place, the time and the size of the logical error. Real shots against shots drawn from the model.
lerr.py sample basis model.pkl rounds hot.npz out.npz"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; from fsamp2 import fsample2; from psample import histories
S,b,f,r,hot,out=A[0],A[1],A[2],int(A[3]),A[4],A[5]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m=M[r]; a=pv.args(m,r); h=np.load(hot); X=np.round(m.xyz[:,:3]).astype(int); T0=X[:,2].min(); nm=len(m.mech)
D=data(S,P,b,r,0,len(h['l']))[0]; w=(h['l']>0)!=h['O']; Q=np.concatenate([fsample2(m,a,10000,np.random.default_rng(901+i))[0] for i in range(len(h['l2'])//10000)]); w2=(h['l2']>0)!=h['O2']; res={}
cen=np.array([np.mean(X[list(D_)][:,:2],0) for D_,o,_ in m.mech]); lay=np.array([X[list(D_)][:,2].min()-T0 for D_,o,_ in m.mech]); size=np.array([len(D_) for D_,o,_ in m.mech]); mp=np.asarray(a['mp']); ns=16; t=time.time()
for tag,DD,ww,O in (('real',D,w,h['O']),('model',Q,w2,h['O2'])):
    k=np.nonzero(ww)[0]; rows=[]
    for i in range(0,len(k),50):
        j=k[i:i+50]; I1,l1,e1=histories(m,DD[j],a,ns,1,O[j],mf=200); I2,l2,e2=histories(m,DD[j],a,ns,2,O[j],mf=200)
        for y in range(len(j)):
            c1=np.unique(I1[y][I1[y]>=0],return_counts=True); c2=np.unique(I2[y][I2[y]>=0],return_counts=True); d={int(u):v/ns for u,v in zip(*c1)}
            for u,v in zip(*c2): d[int(u)]=d.get(int(u),0)-v/ns
            q=[(u,v) for u,v in d.items() if abs(v)>=.3]; rows.append((int(j[y]),float(l1[y]),q))
    res[tag]=rows; print(tag,len(rows),'failing shots, %.0f s'%(time.time()-t),flush=True)
pickle.dump(dict(rows=res,cen=cen,lay=lay,size=size,mp=mp,nm=nm,R=X[:,2].max()-T0+1,n=(len(D),len(Q)),src=np.array([getattr(m,'src',np.arange(nm))[u] if hasattr(m,'src') else -1 for u in range(nm)])),open(out,'wb'))
