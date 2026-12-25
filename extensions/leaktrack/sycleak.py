"""Which qubits leak most on Sycamore 2022, learned without labels? Google names the data qubits 2_4 and 2_6 (arXiv:2207.06431, supplement XVI A) as the ones that leak more than usual in the d=5 run.
sycleak.py [out.json]"""
import sys,glob; out=sys.argv[1] if len(sys.argv)>1 else None; sys.argv=['x']; from sycpipe import *
res={}
for f in sorted(glob.glob('sfit/*d5*_leak_free.pkl')):
    w=os.path.basename(f)[:-4].split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b=w[6]; P=pickle.load(open(f,'rb'))['par']; m=s72.model5(S,p,b,25); c=syc.circuit(p,b,25); CO=c.get_final_qubit_coordinates(); fin=[ins for ins in c.flattened() if ins.name in ('M','MX','MZ')][-1]; data_q={t.value for t in fin.targets_copy()}
    q=P['b']/(P['b']+P['d']); o=np.argsort(-q); n=['%d_%d'%tuple(CO[i][:2]) for i in m.ids]; res['_'.join((S,b))]={n[i]:dict(kind='data' if m.ids[i] in data_q else 'measure',birth=round(float(P['b'][i]),5),rounds=round(float(1/P['d'][i]),2),leaked=round(float(q[i]),4)) for i in o}
    print(S,b,'births per round %.4f'%P['b'].sum(),'leaked qubits at equilibrium %.3f'%q.sum(),'|',' '.join('%s %s b=%.4f stay=%.1f leaked=%.3f;'%(n[i],'data' if m.ids[i] in data_q else 'meas',P['b'][i],1/P['d'][i],q[i]) for i in o[:8]),flush=True)
if out: json.dump(res,open(out,'w'),indent=1)
