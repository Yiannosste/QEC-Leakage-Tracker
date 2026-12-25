"""do two independent data sets name the same leaking gates? gatecmp.py sampleA a.pkl sampleB b.pkl [top]"""
import sys,pickle,numpy as np,stim
from scipy.stats import spearmanr,pearsonr
from g72 import path
def load(S,f):
    z=pickle.load(open(f,'rb')); co={q:tuple(int(v) for v in a) for q,a in stim.Circuit.from_file(path(S,'d5_at_q5_5','X',10)+'/circuit_ideal.stim').get_final_qubit_coordinates().items()}; n=len(z['b'])-len(z['ev']); return {(co[g[0]],co[g[1]],g[2]):(z['b'][n+i],z['h'][i]) for i,g in enumerate(z['ev'])}
a,b=load(sys.argv[1],sys.argv[2]),load(sys.argv[3],sys.argv[4]); top=int(sys.argv[5]) if len(sys.argv)>5 else 14
k=[g for g in a if g in b]; x,y=np.array([a[g][0] for g in k]),np.array([b[g][0] for g in k])
print(len(k),'gate sides, rank correlation %.2f (p %.1g), correlation of log rates %.2f'%(*spearmanr(x,y),pearsonr(np.log(x),np.log(y))[0]),'sum',x.sum().round(5),y.sum().round(5))
nm=lambda g:'(%d,%d) leaks in the gate with (%d,%d), layer %d'%(*g[0],*g[1],g[2])
for i in np.argsort(-(x+y))[:top]: print('%-52s %.5f h %.2f | %.5f h %.2f'%(nm(k[i]),*a[k[i]],*b[k[i]]))
data=np.array([sum(g[0])%2==0 for g in k]); print('share of data qubits as the leaking side: %.2f | %.2f of the rate, %.2f of the gates'%((x*data).sum()/x.sum(),(y*data).sum()/y.sum(),np.mean(data)))
