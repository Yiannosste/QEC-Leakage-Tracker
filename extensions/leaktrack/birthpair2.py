import sys,os; os.environ['SIDE']='0'
from gev import *; import glob
f=sys.argv[1]; r=30; pre=sys.argv[2]; w=os.path.basename(f)[:-4].split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b=w[6]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; tz=np.round(m.xyz[:,2]-m.xyz[:,2].min()).astype(int)
def tot(k):
    g=[pickle.load(open(x,'rb')) for x in sorted(glob.glob(f'innov/{pre}_{k}_*.pkl'))]; return {q:sum(x[q] for x in g) for q in ('J','B','E','n')}
R,Q=tot('real'),tot('sim'); s=R['n']/Q['n']; print('shots',R['n'],Q['n'])
c=stim.Circuit.from_file(path(S,p,b,r)+'/circuit_noisy_si1000.stim'); co=c.get_final_qubit_coordinates(); cz=lambda q:tuple(int(v) for v in co[m.ids[q]])
b1=R['B'][:,4:-4].sum(1); b2=Q['B'][:,4:-4].sum(1)*s; o=np.argsort(-b1); print('births in rounds 4..26, qubit, place: real, model');  print('  ',[(int(m.ids[q]),cz(q),int(b1[q]),int(b2[q]),round(1/pr.d[q],1)) for q in o[:14]])
print('births per round, real / model',np.round(R['B'].sum(0)/R['n'],3),np.round(Q['B'].sum(0)/Q['n'],3))
name={}
for x,k in zip(m.mech,pr.ix[r]):
    t0=min(tz[list(x[0])]) if len(x[0]) else 0
    if k not in name or abs(t0-r//2)<abs(name[k][0]-r//2): name[k]=(t0,[(int(round(m.xyz[d][0])),int(round(m.xyz[d][1])),int(tz[d]-t0)) for d in x[0]],x[1])
res=[]
for q in range(m.nq):
    for d in range(7):
        a,e=R['J'][q,d],Q['J'][q,d]*s; z=(a-e)/np.sqrt(a+e*s+1)
        for k in np.nonzero((z>4)&(a>5))[0]: res.append((z[k],q,d-3,k,a[k],e[k]))
res.sort(reverse=True); print('coincidences beyond the model: z, leaking qubit (place), round of the fault minus round of the birth, detectors of the fault (x, y, round), logical, rate of the fault: seen, expected, share of the births of this qubit')
for z,q,d,k,a,e in res[:45]: print('  %.1f'%z,int(m.ids[q]),cz(q),'%+d'%d,name[k][1],int(name[k][2]),'%.4f:'%pr.p[k,0],'%.0f %.0f  %.2f'%(a,e,(a-e)/max(b1[q],1)))
