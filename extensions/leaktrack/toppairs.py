"""the found pairs after learning: rates in the X and in the Z run, agreement, what they look like. toppairs.py model_X.pkl model_Z.pkl [how many]"""
import pickle,numpy as np,sys
from scipy.stats import spearmanr
R={}
for b in 'XZ':
    z=pickle.load(open(sys.argv[1+'XZ'.index(b)],'rb')); ci=list(z['ci']); 
    for i,k in enumerate(ci):
        if z['isx'][i]: R.setdefault(k[2],{}).setdefault(b,0.); R[k[2]][b]+=z['p'][i] if np.ndim(z['p'][i])==0 else z['p'][i][0]
    print(b,'iterations',z['it']+1,'pair classes',int(z['isx'].sum()),'start rates with z>3, sum %.4f'%sum(v[0] for v in z['cl'].values()))
both=[k for k in R if len(R[k])==2]; x=np.array([R[k]['X'] for k in both]); y=np.array([R[k]['Z'] for k in both]); print('patterns in both',len(both),'only X',sum(1 for k in R if set(R[k])=={'X'}),'only Z',sum(1 for k in R if set(R[k])=={'Z'}))
print('rank correlation %.3f'%spearmanr(x,y)[0],'log correlation %.3f'%np.corrcoef(np.log(x+1e-7),np.log(y+1e-7))[0,1],'sum of rates X %.2e Z %.2e'%(x.sum(),y.sum()))
for k in sorted(R,key=lambda k:-(R[k].get('X',0)+R[k].get('Z',0)))[:int(sys.argv[3]) if len(sys.argv)>3 else 45]:
    X=[(int(a),int(b),int(c)) for a,b,c in k]; kinds=''.join('X' if a%2 else 'Z' for a,b,c in X); print('X %.2f Z %.2f e-4  %s  %s'%(R[k].get('X',0)*1e4,R[k].get('Z',0)*1e4,kinds,X))
