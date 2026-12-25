"""label-free fit of one patch and basis. usage: bem.py patch basis mode iterations shots-per-setting [options as key=value]"""
import sys,time,json,numpy as np
from bl import *
RS=[1,2,4,6,8,12,16,20,30]; STS={'Z':('0','1'),'X':('plus','minus')}
def fit(patch,basis,mode,nit,nb,dcut,delta,NT=NCAL,learnT=True,hop=False,tag='',thr=1,val=False,step=.6,rs=RS,log=print,init=None,vd=None):
    M={r:model(patch,basis,r) for r in rs}; pr=Params(M); pr.W=4.; pr.hop=hop; leak=mode=='leak'; rng=np.random.default_rng(0); kw=dict(K=1000,dcut=dcut,delta=delta)
    if init: pr.load(init); pr.hop=hop
    cal={(s,r):shots(patch,s,r) for s in STS[basis] for r in rs}; tr={k:v[0][:NT] for k,v in cal.items()}; t0=time.time(); hist=[]
    for it in range(nit):
        A,ev,dead=estep(pr,M,tr,rng,nb,leak,kw,thr); mstep(pr,A,(it+1)**-step if it else 1.,leak,1.)
        if not learnT: pr.t[:]=.5
        hist.append(round(ev,3))
    out=dict(patch=patch,basis=basis,mode=mode,tag=tag,time=round(time.time()-t0),ratio=round(float(pr.p.sum()/pr.p0.sum()),3),ev=hist[-3:],dead=dead if nit else 0)
    if leak: a=M[rs[-1]].pB[:,1]>0; out.update(birth=round(float(pr.b[a].mean()),6),init=round(float(pr.b0[a].mean()),6),back=round(float(np.median(pr.d[a])),4))
    if val:
        v=[]; kw=kw if vd is None else dict(K=1000,dcut=vd,delta=vd/10)
        for r in rs:
            if r<4: continue
            for s in STS[basis]:
                D,O=cal[(s,r)][0][NT:NCAL],cal[(s,r)][1][NT:NCAL]; l,e=M[r].run(D,threads=thr,blind=not leak,**kw,**pr.args(M[r],r)); v.append((r,int(((l>0)!=O).sum()),float(np.maximum(e,-1e3).sum()),len(D)))
        out.update(val_fails=sum(x[1] for x in v),val_ev=round(sum(x[2] for x in v)/sum(x[3] for x in v),4),val_n=sum(x[3] for x in v))
    log(json.dumps(out),flush=True); return pr,M
if __name__=='__main__':
    o=dict(x.split('=') for x in sys.argv[6:]); f=lambda k,d:type(d)(eval(o[k])) if k in o else d
    pr,M=fit(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),f('dcut',1e-3),f('delta',1e-4),NT=f('NT',1536),learnT=f('T',True),hop=f('hop',False),tag=' '.join(sys.argv[4:]),val=f('val',True),step=f('step',.6),init=o.get('init'),vd=float(o['vd']) if 'vd' in o else None)
    if 'save' in o: pr.save(o['save'])
