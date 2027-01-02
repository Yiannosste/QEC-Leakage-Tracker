"""validation (shots 20000..24999) of models with gate-born leaks. vgval.py sample basis rounds shots part parts file.pkl ... ('base' = the fit used so far)"""
from vg import *
S,b,rs,n,part,parts=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]); os.makedirs('innov/val',exist_ok=True); fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb'))
for r in rs[part::parts]:
    for f in sys.argv[7:]:
        nm=os.path.basename(f).replace('.pkl',''); g=f'innov/val/{S}_{b}_{nm}_r{r}_{n}.npz'
        if os.path.exists(g): continue
        D,O,_=data(S,P,b,r,20000,20000+n)
        if f=='base': old,M0=restore(S,P,b,fit,[r]); m,a=as6(M0[r]),old.args(M0[r],r)
        else: pv,M=loadg(S,b,[r],pickle.load(open(f,'rb')),fit); m,a=as6(M[r]),pv.args(M[r],r)
        t=time.process_time(); l,e=cas(m,D,a); t=time.process_time()-t; np.savez(g,l=l,e=e,w=(l>0)!=O,t=t); print(nm,'r',r,'failures',int(((l>0)!=O).sum()),'of',n,'evidence %.3f'%e.mean(),'%.0f s, %.0f us/round'%(t,t/n/r*1e6),flush=True)
