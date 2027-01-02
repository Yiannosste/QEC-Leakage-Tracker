"""failure rate on real shots against shots drawn from the learned model, per number of rounds, with the correct sampler. gapr2.py sample basis shots rounds mode"""
import sys; from gev import *; from fsamp2 import fsample2
S,b,n,rs,mode=sys.argv[1],sys.argv[2],int(sys.argv[3]),[int(x) for x in sys.argv[4].split(',')],sys.argv[5]; P='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{P}_{b}_{mode}_ev.pkl','rb'))
for r in rs:
    pr,M=restore(S,P,b,fit,[r]); m=M[r]; a=pr.args(m,r); D,O=fsample2(m,a,n,np.random.default_rng(100+r)) if mode=='leak' else fsample2(m,dict(a,pB=np.zeros_like(a['pB'])) if 'pB' in a else a,n,np.random.default_rng(100+r)); X,Y,_=data(S,P,b,r,0,min(n,25000)); o=[]
    for nm,d,y in (('model',D,O),('real',X,Y)): l,e=cascade(as6(m),d,None,a,mode!='leak',flo=1e-3)[:2]; f=(l>0)!=y; o.append((f.mean(),np.sqrt(f.var()/len(f)),(1/(1+np.exp(np.abs(l)))).mean(),e.mean(),e.std(),d.mean()))
    print(S,b,mode,'r',r,'| model fails %.4f +- %.4f (claims %.4f)  real %.4f +- %.4f (claims %.4f) | ratio %.2f +- %.2f | evidence %.2f %.2f std %.2f %.2f | detections %.4f %.4f'%(o[0][:3]+o[1][:3]+(o[1][0]/o[0][0],o[1][0]/o[0][0]*np.hypot(o[0][1]/o[0][0],o[1][1]/o[1][0]),o[0][3],o[1][3],o[0][4],o[1][4],o[0][5],o[1][5])),flush=True)
