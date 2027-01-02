"""Around a leaked data qubit: do the two checks of the same kind still agree (super-stabilizer)? For every data qubit that is surely leaked at r-1, r, r+1:
correlation of the detections of all pairs of its checks at lag 0 and +-1. chain.py sample basis model.pkl rounds first last innov.npz [sim]"""
from vg import *; from fsamp2 import fsample2
S,b,f,r,a0,a1,inn=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; sim=len(sys.argv)>8
fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); pv,M=loadg(S,b,[r],pickle.load(open(f,'rb')),fit); m0=M[r]; m=as6(m0); a=pv.args(m0,r); co={q:tuple(int(v) for v in x) for q,x in circ(S,b,r).get_final_qubit_coordinates().items()}
D=fsample2(m0,a,a1-a0,np.random.default_rng(a0+7))[0] if sim else data(S,P,b,r,a0,a1)[0]; F=np.load(inn); X=F['X'].astype(np.float32); assert (X.astype(np.uint8)==D[:,m0.key]).all(); g=inn.replace('.npz','_occ.npy')
if os.path.exists(g): oc=np.load(g)
else: oc=np.concatenate([m.run(D[k:k+250],K=1000,dcut=1e-3,delta=1e-4,flo=1e-3,learn=True,occ=True,**a)[3][:,:pv.nu] for k in range(0,len(D),250)]).astype(np.float32); np.save(g,oc)
xyz=np.round(m0.xyz,2); ts=np.round(xyz[:,2]-xyz[:,2].min()).astype(int); at={(int(round(x)),int(round(y)),int(t)):i for i,(x,y,t) in enumerate(zip(xyz[:,0],xyz[:,1],ts))}; T=np.arange(4,r-4); lk=oc>.9; order=np.argsort(-oc[:,:,3:-3].sum((0,2)))
print('sim' if sim else 'real'); print('data qubit | sure leaked rounds | corr at x pair: (x-1)@r with (x+1)@r+1 | same round | (x+1)@r with (x-1)@r+1 || y pair: (y-1)@r with (y+1)@r+1 | same round | (y+1)@r with (y-1)@r+1')
for q in order:
    x,y=co[int(m0.ids[q])]
    if (x+y)%2: continue
    ok=np.stack([lk[:,q,t-1]&lk[:,q,t]&lk[:,q,t+1] for t in T],1); n=ok.sum()
    if n<250: continue
    res=[]
    for A,B in (((x-1,y),(x+1,y)),((x,y-1),(x,y+1))):
        for u,v,L in ((A,B,1),(A,B,0),(B,A,1)):
            if (*u,8) not in at or (*v,8) not in at: res.append(np.nan); continue
            iu=[at[(*u,t)] for t in T]; iv=[at[(*v,t+L)] for t in T]; p,s=X[:,iu][ok],X[:,iv][ok]; res.append(np.corrcoef(p,s)[0,1])
    print((x,y),'%6d |'%n,' '.join('%+.2f'%v for v in res[:3]),' || ',' '.join('%+.2f'%v for v in res[3:]),'  (+-%.2f)'%(1/n**.5))
