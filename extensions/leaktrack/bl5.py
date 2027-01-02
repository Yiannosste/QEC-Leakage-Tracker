"""ibm_boston: label training on top of the label-free fit (calibration shots only)"""
import sys,copy; import bl; from bl import *; from s72 import P5,adam,estep5; from lt5 import LT5
RS=[1,2,4,6,8,12,16,20,30]; STS={'Z':('0','1'),'X':('plus','minus')}
def wrap(m): 
    m=copy.copy(m); m.__class__=LT5; return m.prep5()
def to5(M,f,leak):
    """label-free fit of bl.py -> parameters of the newer code"""
    z=np.load(f); q=P5({r:m for r,m in M.items()},False); old=Params(M); assert np.allclose(old.p0,z['p0'])
    for k,i in old.ci.items(): q.p[q.ci[k]]=z['p'][i]
    q.b0,q.b,q.d=z['b0'].copy(),z['b'].copy(),z['d'].copy()
    for k,i in old.ki.items(): u=z['t'][i]; q.t[q.ki[k],:,0]=u[0]; q.t[q.ki[k],:,1]=1-u[1]
    return q
def cal(patch,b,rs,lo,hi):
    out={}
    for r in rs:
        x=[shots(patch,s,r) for s in STS[b]]; out[r]=(np.concatenate([a[0][lo:hi] for a in x]),np.concatenate([a[1][lo:hi] for a in x]),np.zeros((len(x)*(min(hi,4096)-lo),1),np.uint8))
    return out
def evalb(mode,q,M,ev,vd=1e-4,K=1000):
    f=0; e_=0; n=0; res={}
    for r,(D,O,_) in ev.items():
        l,e=M[r].run(D,K=K,dcut=vd,delta=vd/10,blind=mode!='leak',**q.args(M[r],r)); x=(l>0)!=O; res[r]=x; f+=int(x.sum()); e_+=np.maximum(e,-1e3).sum(); n+=len(x)
    return f,e_/n,n,res
if __name__=='__main__':
    patch,b,mode,f,steps,nb=sys.argv[1:7]; o=dict(x.split('=') for x in sys.argv[7:]); g=lambda k,d:type(d)(eval(o[k])) if k in o else d; NT=g('NT',1536); vd=g('vd',1e-4)
    M={r:wrap(model(patch,b,r)) for r in RS}; q=to5(M,f,mode=='leak'); ev=cal(patch,b,[r for r in RS if r>=4],NT,NCAL); t=time.time(); a=evalb(mode,q,M,ev,vd); print(patch,b,mode,'before',a[:3],'%.0fs'%(time.time()-t),flush=True)
    adam(mode,q,M,cal(patch,b,RS,0,NT),int(steps),int(nb),lr=g('lr',.05),evw=g('evw',.02),dcut=g('dcut',2e-4),delta=g('dcut',2e-4)/10,every=20); c=evalb(mode,q,M,ev,vd); print(patch,b,mode,'after',sys.argv[5:],c[:3],'b/c',sum(int((c[3][r]&~a[3][r]).sum()) for r in ev),sum(int((a[3][r]&~c[3][r]).sum()) for r in ev),'%.0fs'%(time.time()-t),flush=True)
