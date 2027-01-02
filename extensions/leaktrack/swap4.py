"""The learned joint errors of two data qubits between rounds, in the version with found groups: which kinds (XX, XY, ..) and how often, in the X and in the Z runs.
An exchange (swap-like) coupling between two data qubits gives two kinds with equal rates (XX = YY, or XY = YX) and almost no ZZ.   swap4.py [out.json]"""
import pickle,sys,itertools,json,numpy as np; O=sys.argv[1] if len(sys.argv)>1 else None; sys.argv=['x']
from absent import circ
def pats(D): x,y=D; return {'X':{(x-1,y),(x+1,y)},'Z':{(x,y-1),(x,y+1)},'Y':{(x-1,y),(x+1,y),(x,y-1),(x,y+1)}}
def load(S):
    R={}
    for b in 'XZ':
        z=pickle.load(open(f'gfit4/{S}_d5_at_q5_5_{b}.pkl','rb'))
        for i,k in enumerate(z['ci']):
            if k[0]!='x': continue
            q=tuple(sorted((int(x),int(y),int(t)) for x,y,t in k[2])); t0=min(t for _,_,t in q); q=tuple((x,y,t-t0) for x,y,t in q); p=z['p'][i]; R.setdefault(q,{'X':0.,'Z':0.}); R[q][b]+=float(np.mean(p))
    return R
res={}
for S in ('sample_07','sample_11'):
    R=load(S); c=circ(S,'X',10); co={q:tuple(int(v) for v in a) for q,a in c.get_final_qubit_coordinates().items()}; ck={(int(a[0]),int(a[1])) for a in c.get_detector_coordinates().values()}; dq=sorted(v for v in co.values() if sum(v)%2==0 and any((v[0]+d,v[1]+e) in ck for d,e in ((1,0),(-1,0),(0,1),(0,-1)))); out={}
    for A,B in itertools.combinations(dq,2):
        if (A[0]-B[0])**2+(A[1]-B[1])**2>14: continue
        for p in 'XYZ':
            for q in 'XYZ':
                s=(pats(A)[p]&ck)^(pats(B)[q]&ck); k=tuple(sorted((x,y,0) for x,y in s))
                if len(s)>=2 and k in R: out.setdefault((A,B),{})[p+q]=(R[k]['X']*1e4,R[k]['Z']*1e4)
    rows=[]
    for (A,B),v in out.items():
        for u,w,o in (('XX','YY','ZZ'),('XY','YX','ZZ')):
            if u in v and w in v:
                a,d=np.mean(v[u]),np.mean(v[w]); z=np.mean(v.get(o,(0,0))); rows.append((min(a,d),A,B,u,w,v[u],v[w],v.get(o)))
    rows.sort(key=lambda r:-r[0]); print('\n',S,'learned classes',len(R)); res[S]=[]
    for r in rows[:9]:
        print('  %s-%s  %s %.1f/%.1f   %s %.1f/%.1f   ZZ %s'%(r[1],r[2],r[3],*r[5],r[4],*r[6],None if r[7] is None else '%.1f/%.1f'%r[7]),'  all kinds:',' '.join('%s %.1f/%.1f'%(n,*x) for n,x in sorted(out[r[1],r[2]].items()))); res[S].append(dict(qubits=[r[1],r[2]],kinds=[r[3],r[4]],rate_1e4={r[3]:[round(x,2) for x in r[5]],r[4]:[round(x,2) for x in r[6]]},ZZ=None if r[7] is None else [round(x,2) for x in r[7]]))
if O: json.dump(res,open(O,'w'),indent=1)
