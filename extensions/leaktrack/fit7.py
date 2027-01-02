"""refit with births in the middle of a round. fit7.py S patch basis fit.pkl nit nb save.pkl [share=.3 dcut=3e-4 nv=3000 kids=data|all|file]"""
import sys; from mid import *; from pairfit5 import pack2,valid
def refit7(S,patch,b,o,cl,nit,nb,dcut,share=.3,kids=None,rs=RSG,lo=0,hi=20000,seed=1,log=print,start=None):
    t=time.time(); M={}
    for r in rs:
        c=stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); m=pack2(S,patch,b,r,cl) if cl else model5(S,patch,b,r); k=cz_pairs(c,m,kids!='all')[0] if kids in (None,'all') else kids; M[r]=add_kids(c,m,k)
    pr=P7(M,True).start(o,share) if start is None else start(P7(M,True)); log('kids',len(M[rs[-1]].kids),'width',max(m.width for m in M.values()),'F',max(m.F for m in M.values()),'%.0f s'%(time.time()-t),flush=True); rng=np.random.default_rng(seed); tr={r:data(S,patch,b,r,lo,hi) for r in rs}; h=[]
    for it in range(nit):
        A,ev,dead,nll,_=estep5(pr,M,tr,rng,nb,True,dict(K=1000,dcut=dcut,delta=dcut/10)); mstep5(pr,A,(it+1)**-.6 if it else 1.,True); pr.d[pr.n0:]=1; h.append(round(float(ev),3)); log(it,'ev %.3f'%ev,'births: idle %.5f in gates %.5f'%(pr.b[:pr.n0].sum(),pr.b[pr.n0:].sum()),'%.0f s'%(time.time()-t),flush=True)
    return pr,M,h
def dump(f,pr,cl): pickle.dump(dict(cl=cl,par={k:getattr(pr,k) for k in ('p','b0','b','d','t')},ci=list(pr.ci),ki=list(pr.ki),kids=pr.kids,n0=pr.n0),open(f,'wb'))
if __name__=='__main__':
    S,patch,b,f,nit,nb,save=sys.argv[1:8]; g=dict(x.split('=') for x in sys.argv[8:]); o,cl=oldfit(f); o.ki=P5({x:model5(S,patch,b,x) for x in RSG},True).ki
    pr,M,h=refit7(S,patch,b,o,cl,int(nit),int(nb),float(g.get('dcut',3e-4)),float(g.get('share',.3)),kids=g.get('kids') if g.get('kids') in ('all',None) else pickle.load(open(g['kids'],'rb'))); dump(save,pr,cl); m=M[RSG[-1]]
    c=stim.Circuit.from_file(path(S,patch,b,10)+'/circuit_noisy_si1000.stim').get_final_qubit_coordinates(); P=[tuple(int(v) for v in c[int(i)]) for i in m.ids[:m.n0]]
    for q in np.argsort(-np.bincount([x for x,y in m.kids],pr.b[m.n0:],m.n0)-pr.b[:m.n0])[:20]: print(P[q],'idle %.5f return %.3f'%(pr.b[q],pr.d[q]),' '.join('with %s %.5f'%(P[y],pr.b[m.n0+j]) for j,(x,y) in enumerate(m.kids) if x==q),flush=True)
    valid(S,patch,b,'leak',pr,M,RSG[::-1],int(g.get('nv',3000)),tag='mid',levels=[(1e-3,1000,3.),(1e-4,1000,0.)])
