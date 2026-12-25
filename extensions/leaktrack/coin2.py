"""ranking of the coincidences found by coin.py. coin2.py sample basis model.pkl|base prefix rounds [top]"""
from vq2 import *; import glob
S,b,f,pre,r=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]); top=int(sys.argv[6]) if len(sys.argv)>6 else 14; p='d5_at_q5_5'; fit=pickle.load(open(f'gfit/{S}_{p}_{b}_leak_ev.pkl','rb')); old,M0=restore(S,p,b,fit,[r]); m=M0[r]; tz=np.round(m.xyz[:,2]-m.xyz[:,2].min()).astype(int)
def tot(k):
    g=[pickle.load(open(x,'rb')) for x in sorted(glob.glob(f'innov/{pre}_{k}_*.pkl'))]; o={q:sum(x[q].astype(float) if q!='n' else x[q] for x in g) for q in ('Jb','Jd','BB','B','E','n')}; F={}
    for x in g:
        for a,v in x['F'].items(): F[a]=F.get(a,0.)+v
    o['F']=F; o['nc']=g[0]['nc']; return o
R,Q=tot('real'),tot('sim'); s=R['n']/Q['n']; nc=R['nc']; co=stim.Circuit.from_file(path(S,p,b,r)+'/circuit_noisy_si1000.stim').get_final_qubit_coordinates(); z=pickle.load(open(f,'rb')) if f!='base' else dict(ev=[],ci=list(old.ci)); inv={i:k for i,k in enumerate(z['ci'])}
fid=lambda q:'%d%s'%(m.ids[q],tuple(int(v) for v in co[m.ids[q]])) if q<m.nq else 'event%d'%(q-m.nq)
sh=lambda k:' '.join('%d,%d,%d'%(round(x),round(y),t) for x,y,t in inv[k][2])+(' L' if inv[k][1] else '')+('' if inv[k][0]=='x' or inv[k][0][0]=='b' else ' '+str(inv[k][0]))
print('shots',R['n'],Q['n'],'births per shot real %.3f model %.3f'%(R['B'].sum()/R['n'],Q['B'].sum()/Q['n']))
for nm,k in (('leak starts','Jb'),('leak ends','Jd')):
    a,e=R[k],Q[k]*s; zz=(a-e)/np.sqrt(a+e*s+1); o=np.argsort(-zz.ravel())[:top]; print(nm,'with a fault: z, qubit, round of the fault minus round of the leak event, fault, seen, expected; number of pairs with z>4:',int((zz>4).sum()))
    for x in o: q,d,c=np.unravel_index(x,zz.shape); print('  %.1f'%zz[q,d,c],fid(q),'%+d'%(d-3),'[%s]'%sh(c),'%.0f %.0f'%(a[q,d,c],e[q,d,c]))
a,e=R['BB'],Q['BB']*s; zz=(a-e)/np.sqrt(a+e*s+1); o=np.argsort(-zz.ravel())[:top]; print('two leak starts: z>4:',int((zz>4).sum()))
for x in o: q,d,c=np.unravel_index(x,zz.shape); print('  %.1f'%zz[q,d,c],fid(q),'then' if d>3 else 'and',fid(c),'%+d'%(d-3),'%.0f %.0f'%(a[q,d,c],e[q,d,c]))
o=[]
for k in set(R['F'])|set(Q['F']): a,e=R['F'].get(k,0.),Q['F'].get(k,0.)*s; o.append(((a-e)/np.sqrt(a+e*s+2),k,a,e))
o.sort(key=lambda x:-x[0]); print('two faults: pairs with z>4:',sum(x[0]>4 for x in o),'z<-4:',sum(x[0]<-4 for x in o))
for x in o[:top*2]: k,d=divmod(x[1],4); c1,c2=divmod(k,nc); print('  %.1f'%x[0],'[%s] then %+d [%s]'%(sh(c1),d,sh(c2)),'%.0f %.0f'%(x[2],x[3]))
