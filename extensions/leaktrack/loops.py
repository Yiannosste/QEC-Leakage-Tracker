"""Hard shots: what does the chain look like that decides the logical bit? For every shot with a small log odds, the events of the best explanation of L=0 and of L=1 differ by a chain across the patch.
Compare these chains between real shots and shots drawn from the learned model. loops.py sample basis rounds shots out.pkl [max |llr|]"""
import sys; from gev import *; from fsamp2 import fsample2
S,b,r,n,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]; mx=float(sys.argv[6]) if len(sys.argv)>6 else 2.; P='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); pr,M=restore(S,P,b,fit,[r]); m0=M[r]; a=pr.args(m0,r); m=as6(m0); D,O=fsample2(m0,a,n,np.random.default_rng(100+r)); X,Y,_=data(S,P,b,r,0,n); res={}; t0=time.time()
xyz=m0.xyz; t=np.round(xyz[:,2]-xyz[:,2].min()).astype(int); tm=np.array([np.mean([t[d] for d in x[0]]) for x in m0.mech]); nd=np.array([len(x[0]) for x in m0.mech])
for w,(d,y) in dict(real=(X,Y),model=(D,O)).items():
    l,e,_=cascade(m,d,None,a,False,flo=1e-3); h=np.nonzero(np.abs(l)<mx)[0]; f=(l>0)!=y; print(w,'shots',len(d),'failures',int(f.sum()),'hard',len(h),'failures among hard',int(f[h].sum()),'%.0f s'%(time.time()-t0),flush=True); rec=[]
    for i in h:
        c=[]
        for lb in (0,1): q=m.run(d[i:i+1],learn=True,labels=np.array([lb]),evw=1.,labw=1.,K=1000,dcut=1e-4,delta=1e-5,**a)[2]; c.append((q['err'].sum(1),q['birth'].sum(),q['kick'][:m0.np].sum((1,2,3)) if q['kick'].ndim==4 else None))
        rec.append((i,l[i],bool(f[i]),e[i],int(d[i].sum()),[np.nonzero(x[0]>.02)[0] for x in c],[x[0][x[0]>.02] for x in c],[x[1] for x in c]))
    res[w]=rec; print(w,'chains done %.0f s'%(time.time()-t0),flush=True)
pickle.dump(dict(res=res,mech=m0.mech,ck=list(m0.ck),xyz=m0.xyz,t=t,mp=np.asarray(a['mp']),n=n),open(out,'wb'))
