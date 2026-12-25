"""check of the test script on calibration shots only (1536..2047): same decode as btest.py"""
import sys; sys.argv=['btest.py','none','0','1']; exec(open('btest.py').read().split("jobs=[")[0])
for p,b in (('d3_q47','Z'),('d3_q10','Z'),('d5_q43','Z')):
    for mode in ('blind','leak'):
        M={r:model(p,b,r) for r in [1,2]+RT}; g=f'bfit/{p}_{b}_{mode}.npz'; pr=Params(M); assert np.allclose(pr.p0,np.load(g)['p0']); pr.load(g); f=n=0; t=time.time(); us=[0,0,0]; ns=0; ev=0
        for r in RT:
            m6=wrap(M[r]); a=pr.args(M[r],r)
            for s in (('0','1') if b=='Z' else ('plus','minus')):
                X,O,meta=shots(p,s,r); X,O=X[1536:NCAL],O[1536:NCAL]; l,e,u=cascade(m6,X,None,a,mode!='leak'); f+=int(((l>0)!=O).sum()); n+=len(X); ns+=len(X)*r; ev+=e.sum()
                for i,v in enumerate(u): us[i]+=v
        print(p,b,mode,'fails',f,'of',n,'ev %.3f'%(ev/n),'refined',us,'%.0f us/round'%((time.time()-t)/ns*1e6),flush=True)
