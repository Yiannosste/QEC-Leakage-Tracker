import sys,time; import ibm2; from ibm2 import *
g=sys.argv[1]; rs=[int(x) for x in sys.argv[2].split(',')]; n=int(sys.argv[3]); rng=np.random.default_rng(0)
for r in rs:
    t=time.time(); m=model2(g,r); pr=Par({r:m}); b=time.time()-t; D,O=data_of(g,r,'train'); ix=rng.choice(len(D),min(n,len(D)),replace=False); D,O=D[ix],O[ix]; s=f'{g} r{r} det {m.nd} mech {len(m.mech)} cls {len(pr.ci)} kk {len(pr.ki)} q {m.nq} R {m.R} F {m.F} W {m.W} width {m.width}/{m.mean_width:.0f} freeL {m.free_logical} xm {int(xmask(g,r).sum()) if isstab(g) else 0} build {b:.0f}s'
    for leak in (0,1):
        t=time.time(); l,e=decode(m,pr.args(m),D,not leak,levels=[(1e-3,1000,0)],flo=FLO(g),thr=1); s+=f' | {"leak" if leak else "blind"} fail {((l>0)!=O).mean():.3f} ev {np.maximum(e,-1e3).mean():.1f} {(time.time()-t)/len(D)/r*1e3:.2f} ms/rd'
    print(s,flush=True)
