"""pair search at d=5: candidates limited to qubits at most maxd apart; two screening passes, then EM on the survivors"""
import sys; from pairs import *
def faults2(c,m):
    """round -> {detector pattern: set of qubits that can cause it with one Pauli}"""
    X,tick,used,last=geometry(c); flat=list(c.flattened()); pos=np.empty(m.nd,int); pos[m.key]=np.arange(m.nd)
    ks=[(i,q,P,(i,q,P)) for i in tick for q in used for P in 'XZ']; V={g:v[0] for g,v in kick_vectors(flat,ks,c.num_qubits,m.nd,pos).items()}; out={}; mask=(1<<m.nd)-1
    for i in tick:
        for q in used:
            x,z=V[(i,q,'X')],V[(i,q,'Z')]
            for v in (x,z,x^z):
                if v&mask: out.setdefault(tick[i],{}).setdefault(v,set()).add(q)
    return out
def candidates2(c,m,maxd=3.7,maxdet=8,maxspan=2):
    F=faults2(c,m); co=c.get_final_qubit_coordinates(); have={(tuple(D),o) for D,o,p in m.mech}; bit=1<<m.nd; seen={}; r=[]
    nq=max(co)+1; dd=np.full((nq,nq),99.)
    for a in co:
        for b in co: dd[a,b]=np.hypot(co[a][0]-co[b][0],co[a][1]-co[b][1]) if a!=b else 99
    def dets(v):
        D=[]; w=v&(bit-1)
        while w: l=(w&-w).bit_length()-1; D.append(l); w&=w-1
        return D
    for rr,f in F.items():
        L=[(v,sorted(q)) for v,q in f.items()]; n=len(L)
        for a in range(n):
            x,qa=L[a]; near=dd[qa].min(0)
            for b in range(a+1,n):
                y,qb=L[b]; d=near[qb].min()
                if d>maxd: continue
                v=x^y; w=v&(bit-1)
                if not w or bin(w).count('1')>maxdet: continue
                if v in seen: seen[v]=min(seen[v],d); continue
                seen[v]=d
    for v,d in seen.items():
        D=dets(v); o=v>>m.nd&1
        if (tuple(D),o) in have: continue
        z=m.xyz[D][:,2]
        if z.max()-z.min()>=maxspan: continue
        r.append((D,o,d))
    return r
def search(S,patch,b,mode,old,rs0,nb0,rs1,nb1,nit,thr,screen=1.,maxd=3.7,log=print,lo=0,hi=20000,kw=dict(K=1000,dcut=1e-3,delta=1e-5)):
    leak=mode=='leak'; rng=np.random.default_rng(0); p0=2e-5; t=time.time(); cand={}; M0={r:model5(S,patch,b,r) for r in {*rs0,*rs1}}
    for r in sorted({*rs0,*rs1}):
        c=stim.Circuit.from_file(path(S,patch,b,r)+'/circuit_noisy_si1000.stim'); cand[r]=[(D,o,key(M0[r],D,o),d) for D,o,d in candidates2(c,M0[r],maxd)]; log('r',r,'candidates',len(cand[r]),'classes',len({x[2] for x in cand[r]}),'%.0f s'%(time.time()-t),flush=True)
    def build(rs,cl): ME={r:extend5(M0[r],[(D,o) for D,o,k,d in cand[r] if cl is None or k in cl]) for r in rs}; pr=P5(ME,True); return ME,merge(pr,old)
    def step(pr,ME,tr,isx,g,nb):
        A,ev,dead,nll,_=estep5(pr,ME,tr,rng,nb,leak,kw); mstep5(pr,A,g,leak); pr.p[isx]=np.clip((pr.S['p'].sum(1)*pr.W+p0)/(pr.S['n'].sum(1)*pr.W+1),1e-8,.4)[isx][:,None]; return A,ev
    ME,pr=build(rs0,None); tr={r:data(S,patch,b,r,lo,hi) for r in {*rs0,*rs1}}; isx=np.array([k[0]=='x' for k in pr.ci]); names=list(pr.ci); log('width',[ME[r].width for r in rs0],'%.0f s'%(time.time()-t),flush=True)
    A,ev=step(pr,ME,{r:tr[r] for r in rs0},isx,1.,nb0); s=A['p'].sum(1)/np.maximum(A['n'].sum(1),1)/p0; log('screen ev %.3f'%ev,'ratio quantiles',np.round(np.quantile(s[isx],[.5,.9,.95,.99,1]),2),'%.0f s'%(time.time()-t),flush=True)
    cl={names[i]:float(pr.p[i,0]) for i in np.nonzero(isx&(s>screen))[0]}; ME,pr=build(rs1,cl); isx=np.array([k[0]=='x' for k in pr.ci]); names=list(pr.ci); log('left',len(cl),flush=True)
    for i in np.nonzero(isx)[0]: pr.p[i]=cl[names[i]]
    for it in range(nit): A,ev=step(pr,ME,{r:tr[r] for r in rs1},isx,(it+1)**-.6 if it else 1.,nb1); log(it,'ev %.3f'%ev,'extra sum %.4f'%pr.p[isx,0].sum(),'over 1e-4: %d, 3e-4: %d'%((pr.p[isx,0]>1e-4).sum(),(pr.p[isx,0]>3e-4).sum()),'%.0f s'%(time.time()-t),flush=True)
    dist={}; [dist.setdefault(k,d) for r in rs1 for D,o,k,d in cand[r]]; w=sorted([(float(pr.p[i,0]),names[i],dist.get(names[i])) for i in np.nonzero(isx)[0]],key=lambda x:-x[0]); return w
if __name__=='__main__':
    S,patch,b,mode,init,out=sys.argv[1:7]; o=dict(x.split('=') for x in sys.argv[7:]); g=lambda k,d:type(d)(eval(o[k])) if k in o else d; old=P5({r:model5(S,patch,b,r) for r in RSG},True).load(init)
    w=search(S,patch,b,mode,old,eval(o.get('rs0','[10]')),g('nb0',1500),eval(o.get('rs1','[10,20]')),g('nb1',800),g('nit',12),1e-4,maxd=g('maxd',3.7)); pickle.dump(w,open(out,'wb'))
    for x in w[:60]: print('%.5f'%x[0],'dist %.1f'%(x[2] or -1),x[1][1],x[1][2])
