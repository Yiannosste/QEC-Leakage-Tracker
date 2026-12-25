"""Drop the gate leaks below a rate. trimg.py in.pkl out.pkl rate"""
import sys,pickle,numpy as np
z=pickle.load(open(sys.argv[1],'rb')); n=len(z['ev']); nu=len(z['b'])-n; k=[i for i in range(n) if z['b'][nu+i]>float(sys.argv[3])]; j=np.r_[np.arange(nu),nu+np.array(k,int)]
for a in ('b0','b','d'): z[a]=z[a][j]
z['h']=z['h'][k]; z['ev']=[z['ev'][i] for i in k]; pickle.dump(z,open(sys.argv[2],'wb')); print('kept',len(k),'of',n,'rate kept %.5f of %.5f'%(z['b'][nu:].sum(),pickle.load(open(sys.argv[1],'rb'))['b'][nu:].sum()))
