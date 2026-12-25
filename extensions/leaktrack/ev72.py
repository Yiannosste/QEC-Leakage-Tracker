from g72 import *
DECS={'bm_rl':'belief_matching_decoder_with_rl_optimized_prior','ha_rl':'harmony_decoder_with_rl_optimized_prior','cm_rl':'correlated_matching_decoder_with_rl_optimized_prior','ha_corr':'harmony_decoder_with_prior_from_detector_correlations','bm_corr':'belief_matching_decoder_with_prior_from_detector_correlations'}
def evalp(S,patch,b,pr,M,leak,rs=RSG,lo=20000,hi=25000,vd=1e-4,thr=1,K=1000):
    """returns per setting: failures (bool), llr, evidence"""
    out={}
    for r in rs:
        D,O=shots(S,patch,b,r,lo,hi); l,e=M[r].run(D,K=K,dcut=vd,delta=vd/10,blind=not leak,threads=thr,**pr.args(M[r],r)); out[r]=((l>0)!=O,l,e)
    return out
def summary(S,patch,b,res,lo=20000,hi=25000,tag='',log=print,ref=None):
    f={r:v[0] for r,v in res.items()}; n=sum(len(x) for x in f.values()); G={}
    for k,d in DECS.items():
        q=[pred(S,patch,b,r,d,lo,hi)!=shots(S,patch,b,r,lo,hi)[1] for r in f]; G[k]=int(sum(x.sum() for x in q))
    ev=np.mean([np.maximum(v[2],-1e3).mean() for v in res.values()]); ex=sum((1/(1+np.exp(np.abs(v[1])))).sum() for v in res.values())
    o=dict(patch=patch,b=b,tag=tag,fails=int(sum(x.sum() for x in f.values())),exp=round(float(ex)),ev=round(float(ev),4),n=n,google=G)
    if ref is not None: o['bc']=[int(sum((f[r]&~ref[r][0]).sum() for r in f)),int(sum((ref[r][0]&~f[r]).sum() for r in f))]
    log(json.dumps(o),flush=True); return o
if __name__=='__main__':
    S,patch,b,mode,nit,nb=sys.argv[1:7]; o=dict(x.split('=') for x in sys.argv[7:]); g=lambda k,d:type(d)(eval(o[k])) if k in o else d
    t=time.time(); pr,M=fit(S,patch,b,mode,int(nit),int(nb),g('dcut',1e-3),g('delta',1e-4),hop=g('hop',False),tag=' '.join(sys.argv[5:]),init=o.get('init'),rs=eval(o['rs']) if 'rs' in o else RSG,step=g('step',.6))
    if 'save' in o: pr.save(o['save'])
    res=evalp(S,patch,b,pr,M,mode=='leak',vd=g('vd',1e-4),hi=20000+g('nv',5000)); summary(S,patch,b,res,tag=' '.join(sys.argv[4:]),hi=20000+g('nv',5000)); print('time',round(time.time()-t))
