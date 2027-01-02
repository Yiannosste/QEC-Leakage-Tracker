"""Which learned pair classes are products of Pauli errors on two data qubits between rounds? For every pair of data qubits: the rates of XX, YY, XY, YX, ZZ ... in both runs.
An exchange (swap-like) coupling gives XX = YY and XY = YX, and almost no ZZ."""
import pickle,sys,itertools
def pats(D):
    x,y=D; return {'X':{(x-1,y),(x+1,y)},'Z':{(x,y-1),(x,y+1)},'Y':{(x-1,y),(x+1,y),(x,y-1),(x,y+1)}}
for S in ('sample_07','sample_11'):
    o=pickle.load(open('innov/paircls.pkl' if S=='sample_07' else 'innov/paircls_%s.pkl'%S,'rb')); ks=set(o['X'])|set(o['Z']); allc={(x,y) for k in ks for (x,y,t) in k}
    import stim; from absent import circ,P
    c=circ(S,'X',10); co={q:tuple(int(v) for v in a) for q,a in c.get_final_qubit_coordinates().items()}; dq=sorted(v for v in co.values() if sum(v)%2==0); ck={(int(a[0]),int(a[1])) for a in c.get_detector_coordinates().values()}; out={}
    for A,B in itertools.combinations(dq,2):
        if (A[0]-B[0])**2+(A[1]-B[1])**2>14: continue
        for p in 'XYZ':
            for q in 'XYZ':
                s=(pats(A)[p]&ck)^(pats(B)[q]&ck)
                if len(s)<2: continue
                k=tuple(sorted((x,y,0) for x,y in s))
                if k in ks: out.setdefault((A,B),{})[p+q]=(o['X'].get(k,0)*1e4,o['Z'].get(k,0)*1e4)
    print('\n',S,'pairs of data qubits with a learned joint error, rate per round in 1e-4 (X run / Z run)')
    for k,v in sorted(out.items(),key=lambda x:-sum(a+b for a,b in x[1].values())): print('  %s-%s  step (%d,%d): '%(*k,k[1][0]-k[0][0],k[1][1]-k[0][1]),'  '.join('%s %.1f/%.1f'%(n,*v[n]) for n in sorted(v)))
