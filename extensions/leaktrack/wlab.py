"""Labels at d=3. A pair of faults can leave the same syndrome as a single fault and have the other logical effect. The syndrome cannot tell them apart, labels can.
wlab.py patch basis partners(0|1) steps shots lr [mode]"""
import sys; a=sys.argv; sys.argv=['x']; from wilpipe import *; from pairs import candidates,key,extend5,merge
patch,b,part,steps,nb,lr=a[1],a[2],int(a[3]),int(a[4]),int(a[5]),float(a[6]); mode=a[7] if len(a)>7 else 'blind'; S='wil'; tag=f'{patch}_{b}_{mode}_p{part}_{steps}x{nb}_{lr}'
fit=pickle.load(open(f'wfit/wil_{patch}_{b}_{mode}_free.pkl','rb')); RV=[10,30,50]
def build(rs):
    pr0,M0=restore(S,patch,b,fit,rs)
    if not part: return pr0,M0
    M={}
    for r in rs:
        m=M0[r]; c=stim.Circuit.from_file(g72.path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); have={(tuple(D),o) for D,o,p in m.mech}; C=[(D,o) for D,o,s in candidates(c,m) if (tuple(D),1-o) in have]; M[r]=extend5(m,C); 
        if r==rs[0]: print('partners at r',r,len(C),'classes',len({key(m,D,o) for D,o in C}),flush=True)
    pr=merge(P5(M,False),pr0)
    for k,i in pr.ci.items():
        if k not in pr0.ci: pr.p[i]=1e-5
    return pr,M
def val(pr,rs=RV,nv=5000,tag=''):
    q,M=build(rs); q.p=np.array([pr.p[pr.ci[k]] for k in q.ci]); q.b0,q.b,q.d=pr.b0,pr.b,pr.d; q.t=np.array([pr.t[pr.ki[k]] for k in q.ki]) if len(q.ki) else q.t; tot=0; ex=0; o=[]
    for r in rs: D,O,Q=data(S,patch,b,r,20000,20000+nv); l,e,u=cascade(as6(M[r]),D,None,q.args(M[r],r),mode!='leak',levels=[(1e-3,1000,3.),(1e-4,1000,0.)],flo=1e-3); f=int(((l>0)!=O).sum()); tot+=f; ex+=(1/(1+np.exp(np.abs(l)))).sum(); o.append(f)
    G={k:sum(int((pred(S,patch,b,r,d,20000,20000+nv)!=data(S,patch,b,r,20000,20000+nv)[1]).sum()) for r in rs) for k,d in ev72.DECS.items()}; print(tag,'fails',o,'total',tot,'exp %.0f'%ex,G,flush=True)
pr,M=build(RFIT); tr={r:data(S,patch,b,r,0,20000) for r in RFIT}; val(pr,tag='start'); t=time.time()
for s,(st,l) in enumerate(((steps,lr),(steps,lr*.4)),1):
    adam(mode,pr,M,tr,st,nb,lr=l,dcut=2e-4,delta=2e-5,seed=s,every=max(st//4,1)); val(pr,tag=f'{tag} stage {s} {time.time()-t:.0f} s')
    pickle.dump(dict(p=pr.p,ci=list(pr.ci),b0=pr.b0,b=pr.b,d=pr.d,t=pr.t),open(f'wfit/lab_{tag}.pkl','wb'))
