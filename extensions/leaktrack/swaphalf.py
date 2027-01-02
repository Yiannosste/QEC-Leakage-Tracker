"""Test of the found error groups that needs no labels. An exchange of two data qubits makes two kinds of double error (XX and YY, or XY and YX). Where the model before the search holds only one of the two,
does the search find the other one more often than any other double error of the same two qubits?   swaphalf.py [out.json]"""
import pickle,itertools,json,sys,numpy as np; OUT=sys.argv[1] if len(sys.argv)>1 else None; sys.argv=['x']; res={}
from collections import defaultdict
def pats(D,ck): x,y=D; X={(x-1,y),(x+1,y)}&ck; Z={(x,y-1),(x,y+1)}&ck; return {'X':X,'Z':Z,'Y':X|Z}
from absent import circ
for S in ('sample_07','sample_11'):
    c=circ(S,'X',10); co={q:tuple(int(v) for v in a) for q,a in c.get_final_qubit_coordinates().items()}; ck={(int(a[0]),int(a[1])) for a in c.get_detector_coordinates().values()}; dq=sorted(v for v in co.values() if sum(v)%2==0 and any((v[0]+d,v[1]+e) in ck for d,e in ((1,0),(-1,0),(0,1),(0,-1))))
    old={}; new={}
    for b in 'XZ':
        z=pickle.load(open(f'gfit4/{S}_d5_at_q5_5_{b}.pkl','rb')); isx=np.array(z['isx'])
        for i,k in enumerate(z['ci']):
            if k[0]!='x': continue
            q=[(int(x),int(y),int(t)) for x,y,t in k[2]]
            if len({t for *_,t in q})>1: continue
            q=frozenset((x,y) for x,y,t in q); T=new if isx[i] else old; T.setdefault(q,{'X':0.,'Z':0.})[b]+=float(np.mean(z['p'][i]))
    T=defaultdict(list); rows=[]
    for A,B in itertools.combinations(dq,2):
        if (A[0]-B[0])**2+(A[1]-B[1])**2>14: continue
        pa,pb=pats(A,ck),pats(B,ck); key={p+q:frozenset(pa[p]^pb[q]) for p in 'XYZ' for q in 'XYZ'}; r=lambda T,k:min(T.get(key[k],{'X':0,'Z':0}).values())
        for u,w in (('XX','YY'),('YY','XX'),('XY','YX'),('YX','XY')):
            if r(old,u)<1e-4 or r(old,w)>2e-5: continue   # one half in the old model, the other missing
            T['partner'].append(r(new,w)); 
            for o in key:
                if o not in (u,w) and len(key[o])>=2 and r(old,o)<=2e-5: T['others'].append(r(new,o))
            rows.append(dict(qubits=[A,B],known=u,known_rate_1e4=round(r(old,u)*1e4,2),missing=w,found_rate_1e4=round(r(new,w)*1e4,2)))
            print(S,A,B,'old',u,'%.1f'%(r(old,u)*1e4),'| new partner',w,'%.2f'%(r(new,w)*1e4),'| new others',' '.join(f'{o} {r(new,o)*1e4:.2f}' for o in key if o not in (u,w) and r(old,o)<=2e-5))
    res[S]=dict(cases=rows,**{k:dict(cases=len(v),found=int((np.array(v)>2e-5).sum()),mean_rate_1e4=round(float(np.mean(v))*1e4,3)) for k,v in T.items()})
    for k,v in T.items(): v=np.array(v); print(S,k,'cases',len(v),'found',int((v>2e-5).sum()),'mean rate %.2fe-4'%(v.mean()*1e4))
a,b=[[sum(res[S][k][x] for S in res) for x in ('found','cases')] for k in ('partner','others')]
from scipy.stats import fisher_exact
res['together']=dict(partner_found=a[0],partner_cases=a[1],others_found=b[0],others_cases=b[1],p=float('%.2g'%fisher_exact([[a[0],a[1]-a[0]],[b[0],b[1]-b[0]]],alternative='greater')[1])); print(res['together'])
if OUT: json.dump(res,open(OUT,'w'),indent=1)
