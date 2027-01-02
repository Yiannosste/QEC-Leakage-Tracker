"""Error per round on Willow over 10 to 250 rounds, the way Google fits it (weighted straight line through ln(1-2p), checked with protocol.py on Libra: 3.49 and 1.71 published, same here).
wlong.py out.json folder:first_shot:pattern ..     pattern holds {p} {b} {r}; every file must be there, otherwise nothing is printed about failures
PATCHES=d5_at_q4_7,.. ROUNDS=10,30,.. in the environment. NAME=label of my decoder"""
import sys,os,json; A=sys.argv[1:]; sys.argv=['x']; from wilpipe import *; from scipy.stats import binomtest
PS=os.environ.get('PATCHES','d5_at_q4_7,d5_at_q6_5,d5_at_q6_9,d5_at_q8_7').split(','); RS=[int(x) for x in os.environ.get('ROUNDS','10,30,50,70,90,110,130,150,170,190,210,230,250').split(',')]; NM=os.environ.get('NAME','mine'); OUT=A[0]; F={}
AQ={5:dict(both=3.03,err=.03,X=3.30,Z=2.755),7:dict(both=1.43,err=.03,X=1.55,Z=1.30),3:dict(both=6.50,err=.06)}
miss=[]
for r in RS:
    for p in PS:
        for b in 'XZ':
            for a in A[1:]:
                fd,lo,pt=a.split(':'); f=f'{fd}/{pt.format(p=p,b=b,r=r)}'
                if os.path.exists(f): F[p,b,r]=(f,int(lo)); break
            else: miss.append((p,b,r))
if miss: print('files missing:',len(miss),miss[:4]); sys.exit()
E={}
for (p,b,r),(f,lo) in F.items():
    z=np.load(f); l=z['llr']; n=len(l); lo=int(z['first']) if 'first' in z else lo; O=g72.shots('wil',p,b,r,lo,lo+n)[1].ravel().astype(bool); E[NM,p,b,r]=(l>0)!=O
    for k,d in ev72.DECS.items(): E[k,p,b,r]=pred('wil',p,b,r,d,lo,lo+n)!=O
KS=[NM]+list(ev72.DECS)
def slope(c,n):
    """c: failures (.., rounds), n: shots (rounds,)"""
    q=np.clip(c/n,.5/n,.4999); y=np.log(1-2*q); s=2*np.sqrt(q*(1-q)/n)/(1-2*q); w=1/s**2; r=np.array(RS,float); mr=(w*r).sum(-1,keepdims=True)/w.sum(-1,keepdims=True); my=(w*y).sum(-1,keepdims=True)/w.sum(-1,keepdims=True); return .5*(1-np.exp((w*(r-mr)*(y-my)).sum(-1)/(w*(r-mr)**2).sum(-1)))
rng=np.random.default_rng(0); B=4000; C={}; SB={}; S0={}
for p in PS:
    for b in 'XZ':
        n=np.array([len(E[NM,p,b,r]) for r in RS],float); bs={k:np.zeros((B,len(RS))) for k in KS}
        for i,r in enumerate(RS): # paired bootstrap over the joint outcome of all decoders
            code=sum((E[k,p,b,r].astype(int)<<j) for j,k in enumerate(KS)); cnt=np.bincount(code,minlength=1<<len(KS)); mm=rng.multinomial(int(n[i]),cnt/cnt.sum(),size=B)
            for j,k in enumerate(KS): bs[k][:,i]=mm[:,[x for x in range(1<<len(KS)) if x>>j&1]].sum(1)
        for k in KS: S0[k,p,b]=1e3*slope(np.array([E[k,p,b,r].sum() for r in RS],float),n); SB[k,p,b]=1e3*slope(bs[k],n)
ci=lambda x:[round(float(v),4) for v in np.percentile(x,[2.5,97.5])]; mean=lambda D,k,bb='XZ':np.mean([D[k,p,b] for p in PS for b in bb],0)
res={'rounds':RS,'patches':PS,'shots':{r:int(sum(len(E[NM,p,b,r]) for p in PS for b in 'XZ')) for r in RS},'error per round, 1e-3':{},'failures':{k:{r:int(sum(E[k,p,b,r].sum() for p in PS for b in 'XZ')) for r in RS} for k in KS}}
for k in KS: res['error per round, 1e-3'][k]=dict(both=round(float(mean(S0,k)),4),ci=ci(mean(SB,k)),X=round(float(mean(S0,k,'X')),4),Xci=ci(mean(SB,k,'X')),Z=round(float(mean(S0,k,'Z')),4),Zci=ci(mean(SB,k,'Z')),per_patch={p:{b:round(float(S0[k,p,b]),3) for b in 'XZ'} for p in PS})
d=int(PS[0][1]); aq=AQ[d]; res['AlphaQubit published (2408.13687, table S1)']=aq; m=mean(SB,NM); l=mean(SB,'li'); res['mine / Libra']=dict(ratio=round(float(mean(S0,NM)/mean(S0,'li')),4),ci=ci(m/l)); u=rng.normal(aq['both'],aq['err'],B); res['mine - AlphaQubit']=dict(diff=round(float(mean(S0,NM)-aq['both']),4),ci=ci(m-u),chance_mine_is_lower=round(float((m<u).mean()),4))
al=lambda k:np.concatenate([E[k,p,b,r] for p in PS for b in 'XZ' for r in RS]); x,y=al(NM),al('li'); g,h=int((x&~y).sum()),int((y&~x).sum()); res['all shots']={k:int(al(k).sum()) for k in KS}; res['all shots']['n']=len(x); res['against Libra']=dict(only_mine_wrong=g,only_libra_wrong=h,change=round(float(x.sum()/y.sum()-1),4),p=float(binomtest(g,g+h).pvalue))
json.dump(res,open(OUT,'w'),indent=1)
for k,v in res['error per round, 1e-3'].items(): print('%-8s %.3f [%.3f, %.3f]  X %.3f  Z %.3f'%(k,v['both'],*v['ci'],v['X'],v['Z']))
print('AlphaQubit published',aq); [print(k,res[k]) for k in ('mine / Libra','mine - AlphaQubit','all shots','against Libra')]; print('failures per round count',res['failures'])
