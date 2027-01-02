"""Do leaks that start in a gate go on in the next round? Mean of h over data and over check qubits, weighted by the learned rate"""
import sys,pickle,numpy as np
from gate import *
for a in sys.argv[1:]:
    S,b,f=a.split(':'); z=pickle.load(open(f,'rb')); n=len(z['ev']); nu=len(z['b'])-n; r=z['b'][nu:]; h=z['h']; c=stim.Circuit.from_file(path(S,'d5_at_q5_5',b,10)+'/circuit_noisy_si1000.stim'); co={q:tuple(int(v) for v in x) for q,x in c.get_final_qubit_coordinates().items()}; ty=np.array([sum(co[g[0]])%2 for g in z['ev']])
    for t,nm in((0,'data '),(1,'check')): k=ty==t; print(S,b,nm,'gate sides',k.sum(),'sum of rates %.5f  mean h weighted %.2f  median h of those above 5e-5: %.2f (n=%d)'%(r[k].sum(),(r*h)[k].sum()/r[k].sum(),np.median(h[k&(r>5e-5)]) if (k&(r>5e-5)).any() else np.nan,(k&(r>5e-5)).sum()),' '.join('%s:%.2f'%(''.join(map(str,co[z['ev'][i][0]]))+'-'+''.join(map(str,co[z['ev'][i][1]])),h[i]) for i in np.argsort(-r) if k[i] and r[i]>5e-5))
