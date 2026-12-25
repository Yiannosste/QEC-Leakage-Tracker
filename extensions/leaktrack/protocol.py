"""Which fit gives Google's published error per cycle? Libra on all 50,000 shots: d3 7.12, d5 3.49, d7 1.71 (1e-3), table S1 of 2408.13687"""
import sys,json; sys.argv=['x']; from wilpipe import *
P={'d3':['d3_at_q10_7','d3_at_q2_7','d3_at_q4_5','d3_at_q4_9','d3_at_q6_11','d3_at_q6_3','d3_at_q6_7','d3_at_q8_5','d3_at_q8_9'],'d5':['d5_at_q4_7','d5_at_q6_5','d5_at_q6_9','d5_at_q8_7'],'d7':['d7_at_q6_7']}
RA=[10,30,50,70,90,110,130,150,170,190,210,230,250]; N=50000; E={}
import numpy as np
def ob(p,b,r): return g72.rd(f'{g72.path("wil",p,b,r)}/obs_flips_actual.b8',N,1)[:,0].astype(bool)
for d in ('d3','d5','d7'):
    for p in P[d]:
        for b in 'XZ':
            for r in RA:
                O=ob(p,b,r)
                for k,dec in ev72.DECS.items():
                    f=g72.rd(f'{g72.path("wil",p,b,r)}/decoding_results/{dec}/obs_flips_predicted.b8',N,1)[:,0].astype(bool)!=O; E[k,p,b,r]=(int(f[:25000].sum()),int(f[25000:].sum()))
pickle.dump(E,open('wil_google_counts.pkl','wb'))
def fit(e,n,rs,kind):
    r=np.array(rs,float); y=np.log(1-2*np.array(e)/n); s=2*np.sqrt(np.array(e)/n*(1-np.array(e)/n)/n)/(1-2*np.array(e)/n)
    if kind=='plain': a=np.polyfit(r,y,1)[0]
    elif kind=='weighted': a=np.polyfit(r,y,1,w=1/s)[0]
    elif kind=='origin': a=(r*y).sum()/(r*r).sum()
    elif kind=='origin weighted': a=(r*y/s**2).sum()/(r*r/s**2).sum()
    return .5*(1-np.exp(a))
for nm,rs in (('10..250',RA),('30..250',RA[1:]),('10..110',[10,30,50,70,90,110])):
    for kind in ('plain','weighted','origin','origin weighted'):
        print('%-20s %-16s'%(nm,kind),' | '.join('%s '%d+' '.join('%s %.3f'%(k,1e3*np.mean([fit([sum(E[k,p,b,r]) for r in rs],N,rs,kind) for p in P[d] for b in 'XZ'])) for k in ('li',)) for d in P),'| Libra d5 Z %.3f X %.3f'%tuple(1e3*np.mean([fit([sum(E['li',p,b,r]) for r in rs],N,rs,kind) for p in P['d5']]) for b in 'ZX'),'| first half %.3f second half %.3f'%tuple(1e3*np.mean([fit([E['li',p,b,r][h] for r in rs],N/2,rs,kind) for p in P['d5'] for b in 'XZ']) for h in (0,1)))
