import sys,time,os; p,b,rs=sys.argv[1],sys.argv[2],eval(sys.argv[3]); sys.argv=['x']; from wilpipe import *; import fastmodel,pickle
fit=pickle.load(open(f'wfit/wil_{p}_{b}_leak_free.pkl','rb')); cl=fit['cl']; print(p,b,'pair classes',len(cl))
for r in rs:
    t=time.time(); A=fastmodel.pack_fast('wil',p,b,r,cl); t1=time.time()-t; t=time.time(); B=gpipe._pack_old('wil',p,b,r,cl); t2=time.time()-t
    a={(tuple(D),o):k for (D,o,_),k in zip(A.mech,A.ck)}; c={(tuple(D),o):k for (D,o,_),k in zip(B.mech,B.ck)}; ex=[(D,o,a[D,o]) for D,o in a if (D,o) not in c]; ms=[(D,o,c[D,o]) for D,o in c if (D,o) not in a]
    print('r',r,'fast',len(a),'%.0f s'%t1,'| old',len(c),'%.0f s'%t2,'| only fast',len(ex),'only old',len(ms),'| same classes',all(a[k]==c[k] for k in a if k in c)); L=int(A.xyz[:,2].max()); print('   rounds of the extra ones',sorted({int(min(A.xyz[x,2] for x in D)) for D,o,k in ex}),'last',L)
