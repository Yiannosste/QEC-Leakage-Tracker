"""control for vg.py: the same amount of EM, but without gate-born leaks. vg0.py sample basis out.pkl rounds screen_steps screen_shots its shots eta"""
from vg import *
S,b,out,rs,s1,n1,its,nb,eta=sys.argv[1],sys.argv[2],sys.argv[3],[int(x) for x in sys.argv[4].split(',')],int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]),int(sys.argv[8]),float(sys.argv[9]); log=lambda *a:print(*a,flush=True); t0=time.time()
fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); r1=[r for r in rs if r<=20] or rs[:1]; pv,M,M0,old,E,evs=setup(S,b,rs,[],fit); tr={r:data(S,P,b,r,0,20000) for r in rs}
em(pv,{r:M[r] for r in r1},{r:tr[r] for r in r1},s1,n1,eta,11,log,[]); em(pv,M,tr,its,nb,eta,77,log,[]); pickle.dump(pack(pv,evs,rs),open(out,'wb')); log('done %.0f s'%(time.time()-t0))
