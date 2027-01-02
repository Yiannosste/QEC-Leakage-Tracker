"""Second learning pass for the new kick basis. The learned chances start at 1/2, and 1/2 is a saddle point: while a leak goes on, only the square of (1-2p) can be seen.
So the first pass leaves 1/2 very slowly. This pass moves every learned chance further away from 1/2, on the side it already chose, and runs EM again.
absent2.py sample basis in.pkl out.pkl rounds its shots eta"""
from absent import *
S,b,start,out,rs,its,nb,eta=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],[int(x) for x in sys.argv[5].split(',')],int(sys.argv[6]),int(sys.argv[7]),float(sys.argv[8]); log=lambda *a:print(*a,flush=True); t0=time.time()
fit=pickle.load(open(f'gfit/{S}_{P}_{b}_leak_ev.pkl','rb')); z=pickle.load(open(start,'rb')); pv,M,cl=loadA(S,b,rs,z,fit,'absent'); pr=pv.o; co={q:tuple(int(v) for v in a) for q,a in circ(S,b,rs[0]).get_final_qubit_coordinates().items()}; nm=lambda g:'%s-%s/%d'%(''.join(map(str,co[g[0]])),''.join(map(str,co[g[1]])),g[2]); n=0
for k,s in cl.items():
    i=pr.ki.get(k)
    if i is None or all(x[0] for x in s): continue
    d=np.array([pr.t[i][0,1],pr.t[i][1,0]]).mean()-.5 if pr.t[i].shape==(2,2) else None
    if d is None: raise SystemExit('unexpected shape %s'%(pr.t[i].shape,))
    q=.5+np.sign(d)*min(.35,2*abs(d)); f=pr.t[i].copy(); f[:]=q; pr.t[i]=f; n+=1
log('pushed',n,'classes, set up in %.0f s'%(time.time()-t0)); tr={r:data(S,P,b,r,0,20000) for r in rs}; em(pv,M,tr,its,nb,eta,77,log,[nm(g) for g in z['ev']]); q=pack(pv,z['ev'],rs); q['kind']='absent'; pickle.dump(q,open(out,'wb')); res=[]
for k,s in cl.items():
    i=pr.ki.get(k)
    if i is not None and k[1][0]=='b' and not all(x[0] for x in s): res.append((abs(pr.t[i].mean()-.5),co[int(M[rs[0]].ids[k[0]])],k[2:],pr.t[i]))
for x in sorted(res,key=lambda x:-x[0])[:30]: log('qubit',x[1],'pivot',tuple(int(round(v)) for v in x[2]),'chance',np.round(x[3],2).tolist())
