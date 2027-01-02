"""error per round of the decoders that Google ships with the Willow data, first half of the shots only"""
import sys; sys.argv=['x']; from wilpipe import *
P={'d3':sorted(p for p in os.listdir(WR) if p.startswith('d3')),'d5':sorted(p for p in os.listdir(WR) if p.startswith('d5')),'d7':['d7_at_q6_7']}; n=25000; R={}
for g,ps in P.items():
    for b in 'XZ':
        for k,d in ev72.DECS.items():
            v=[]
            for p in ps:
                rs=[r for r in RALL if os.path.exists(g72.path('',p,b,r))]; E=[(pred('',p,b,r,d,0,n)!=g72.rd(g72.path('',p,b,r)+'/obs_flips_actual.b8',50000,1)[:n,0].astype(bool)).mean() for r in rs]; v.append(eps(E,n,rs))
            R[g,b,k]=100*np.mean(v)
    print(g,len(ps),{k:'X %.4f Z %.4f mean %.4f'%(R[g,'X',k],R[g,'Z',k],(R[g,'X',k]+R[g,'Z',k])/2) for k in ev72.DECS},flush=True)
