"""Tables for ibm_boston and ibm_miami, paired on the same shots. Decoders that learn with labels are compared only with each other, and so are those without.
ibm2_sum.py val|test dir out.json   reads {part}_{group}_{version}.npz"""
import sys,os,json,glob,numpy as np; from scipy.stats import binomtest; from ibm2 import G
from ibm2_test import family
part,d,out=sys.argv[1:4]; FREE=('bm','blind','v1','v3t','v3'); LAB=('vote','stream','stack','labblind','lab'); W={}
for f in glob.glob(f'{d}/{part}_*.npz'):
    b=os.path.basename(f)[len(part)+1:-4]; g=next((g for g in G if b.startswith(g+'_') and '_' not in b[len(g)+1:]),None)
    if g: z=np.load(f); W[g,b[len(g)+1:]]={int(k[1:]):z[k] for k in z.files if k[0]=='w' and int(k[1:])>=1}
R=dict(part=part,counts={},per_round={},pairs={}); rng=np.random.default_rng(0)
for g,v in sorted(W): R['counts'].setdefault(g,dict(shots=sum(map(len,W[g,v].values()))))[v]=int(sum(x.sum() for x in W[g,v].values())); R['per_round'].setdefault(g,{})[v]={r:int(W[g,v][r].sum()) for r in sorted(W[g,v])}
fam={}; [fam.setdefault(family(g),[]).append(g) for g in G if any((g,v) in W for v in FREE+LAB)]
for F,gs in fam.items():
    for S in (FREE,LAB):
        for i,b in enumerate(S):
            for a in S[i+1:]:
                P=[(g,r) for g in gs if (g,a) in W and (g,b) in W for r in W[g,a]]
                if not P: continue
                x=y=n1=n2=0; bx=np.zeros(4000); by=np.zeros(4000); win={}
                for g,r in P:
                    u,v=W[g,a][r],W[g,b][r]; assert len(u)==len(v); n=len(u); c=[int((u&v).sum()),int((u&~v).sum()),int((~u&v).sum())]; x+=c[0]+c[1]; y+=c[0]+c[2]; n1+=c[1]; n2+=c[2]; win[g]=win.get(g,0)+c[1]-c[2]; q=rng.multinomial(n,[c[0]/n,c[1]/n,c[2]/n,1-sum(c)/n],4000); bx+=q[:,0]+q[:,1]; by+=q[:,0]+q[:,2]
                ci=np.percentile(bx/np.maximum(by,1)-1,[2.5,97.5]); e=dict(a=x,b=y,shots=sum(len(W[g,a][r]) for g,r in P),only_a=n1,only_b=n2,change=x/y-1,ci=[float(t) for t in ci],p=float(binomtest(n1,n1+n2).pvalue) if n1+n2 else 1.,groups_won=sum(t<0 for t in win.values()),groups=len(win)); R['pairs'][f'{F}: {a} vs {b}']=e
                print('%-12s %8s vs %-8s %6d vs %6d of %7d  %+.1f %% [%.1f, %.1f]  p %.1e  groups won %d/%d'%(F,a,b,x,y,e['shots'],100*e['change'],100*ci[0],100*ci[1],e['p'],e['groups_won'],len(win)))
json.dump(R,open(out,'w'),indent=1)
