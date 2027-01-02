"""The stage with labels as one penalized logistic regression on all learning shots (mmi.py), for the final models (pairx.py format: found pairs, gate leaks).
Every shot gives its log-odds and the derivative with respect to every rate. Then the rates move so that the right logical answer becomes likelier.
The penalty holds each rate near its value without labels, as strongly as the syndrome has shown it. Its strength comes from cross-validation inside the learning shots 0..19999.
CHIP=syc PATCH=.. SAMPLE=.. mmi4.py basis in.pkl out.pkl [key=value ..]     twin, twinx = starting share of the twins with the other logical bit, 0 = none"""
import sys,os; A=sys.argv[1:]; S=os.environ['SAMPLE']; sys.argv=['x']
from pairx import *
sys.argv=['x',S]; import mmi; from mmi import *; sys.argv=['x']
b,start,out=A[:3]; C=dict(DEF,twin=.05,twinx=.3,nevents=1500,lcut=8.,keep=.05,c0=5.); C.update({k:json.loads(v) for k,v in (x.split('=') for x in A[3:])}); t0=time.time(); log=lambda *a,**k:print(*a,flush=True)
fit=fitof(S,b); z=pickle.load(open(start,'rb')); nice=lambda k:tuple(sorted((round(float(x),2),round(float(y),2),int(t)) for x,y,t in k))
def twins(z):
    R={}; cl=dict(z.get('cl',{}))
    for k,i in z_index(z).items():
        q=(nice(k[2]),k[1]); p=float(np.mean(z['p'][i]))
        if k[0] in ('x',('b',0)) or any(abs(v-round(v))>1e-6 for x,y,t in q[0] for v in (x,y)): R[q]=(max(R.get(q,(0,0))[0],p),k[0]=='x')
    tw={(k,1-o):((C['twinx'] if x else C['twin'])*p,0.) for (k,o),(p,x) in R.items() if (k,1-o) not in R}; cl.update({k:v for k,v in tw.items() if k not in cl}); return cl,len(tw)
z_index=lambda z:{k:i for i,k in enumerate(z['ci'])}
cl,nt=twins(z) if C['twin'] else (dict(z.get('cl',{})),0)
if cl: pv,M,_c,isx=loadX(S,b,RSG,z,fit,cl,1.,1.)
else: pv,M,_c=loadA(S,b,RSG,z,fit,z.get('kind','old')); isx=np.zeros(len(pv.o.p),bool)
pr=pv.o; ic=z_index(z)
for k,i in pr.ci.items():
    if k in ic: pr.p[i]=z['p'][ic[k]]
pr.sc=pr.sc&False; nu=pv.nu; fixed=[]
def fix(): pr.d[nu:]=1.; fixF(pr)
_args=pr.args
def args(m,r):
    a=_args(m,r)
    if len(pv.ev):
        H=np.zeros((m.nq,m.nq))
        for e,(q,_) in enumerate(pv.ev): H[nu+e,q]=pv.h[e]
        a['H']=H
    return a
pr.args=args; fix(); mmi.restore=lambda S_,p_,b_,f_:(pr,M); L,npar=layout(pr,True); log(P,S,b,'classes',len(pr.p),'twins',nt,'parameters',npar,'%.0f s'%(time.time()-t0)); info=[]
hold=np.zeros(npar,bool)   # a gate leak lives one round and its partner flips for sure: not learned
if len(pv.ev): hold[L['d']]=np.arange(len(pr.b))>=nu; F=np.array([k[1]=='F' for k in pr.ki]); hold[L['t']]=np.repeat(F,2)
for u in range(C['outer']):
    Q=collect(S,P,b,'leak',None,C,C['procs'],log); Q['N'][hold]=1e12; lam,res=cv(Q,C['lams'],log=log); x,o=solve(Q['J'],Q['l'],Q['y'],Q['w'],Q['N'],lam); put(pr,L,theta(pr,L)+x); fix(); info.append(dict(lam=lam,cv={str(k):v for k,v in res.items()},fails=Q['fails'],n=Q['n'],big=float(np.abs(x).max()))); log('round',u+1,json.dumps(info[-1]),'%.0f s'%(time.time()-t0))
    if C['outer']>1: pickle.dump(None,open(out+'.part','wb'))
q=pack(pv,z['ev'],RSG); q.update(kind=z.get('kind','old'),cl=cl,isx=isx,labels=dict(C),mmi=info); pickle.dump(q,open(out,'wb'))
if os.path.exists(out+'.part'): os.remove(out+'.part')
i=np.argsort(-np.abs(x))[:8]; log('largest moves',np.round(x[i],2).tolist()); log('done %.0f s'%(time.time()-t0))
