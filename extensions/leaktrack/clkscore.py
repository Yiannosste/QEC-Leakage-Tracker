"""Scores the test of the clock once. clkscore.py out.json   (needs all files of the four runs in FROZEN_clock.json)"""
import json,sys,os; os.environ['CHIP']='72'; O_=sys.argv[1]; sys.argv=['x']
from s72 import *; import s72; from scipy.stats import binomtest
J=json.load(open('FROZEN_clock.json')); W={}; GG={}; import g72
def labels(S,P,b,r,lo,hi): return data(S,P,b,r,lo,hi)[1].ravel().astype(bool)
for k,C in J['runs'].items():
    for r,(lo,hi) in C['shots'].items():
        for b in 'XZ':
            z=np.load(f"{C['out']}/{C['sample']}_{C['patch']}_{b}_offline_r{r}.npz"); assert len(z['llr'])==hi-lo and int(z['first'])==lo
            W[k,b,int(r)]=(z['llr']>0)!=labels(C['sample'],C['patch'],b,int(r),lo,hi); W[k,b,int(r),'e']=z['ev']
def cmp(new,old):
    T=[0,0,0,0]; e=[]; per={}
    for b in 'XZ':
        for r in range(5,51,5):
            a,c=W[old,b,r],W[new,b,r]; q=[int(a.sum()),int(c.sum()),int((a&~c).sum()),int((c&~a).sum())]; T=[x+y for x,y in zip(T,q)]; e.append((W[new,b,r,'e']-W[old,b,r,'e']).mean()/r); per[f'{b}{r}']=q[:2]
    d=(T[3]-T[2])/T[0]; s=(T[2]+T[3])**.5/T[0]
    return {'failures without':T[0],'failures with the clock':T[1],'only the old one wrong':T[2],'only the new one wrong':T[3],'change in %':100*d,'95 % interval in %':[100*(d-1.96*s),100*(d+1.96*s)],'p (exact McNemar)':binomtest(T[2],T[2]+T[3]).pvalue,'log-evidence gain per round and shot':float(np.mean(e)),'shots':20*25000,'per run (without, with)':per}
R={'d = 3 code at q5_7, shots no version had seen':cmp('d3_clock','d3_same'),'d = 5, shots that earlier versions were scored on':cmp('d5_clock','d5_final')}
json.dump(R,open(O_,'w'),indent=1)
for k,v in R.items(): print(k); [print('  ',a,x) for a,x in v.items() if a[:3]!='per']
