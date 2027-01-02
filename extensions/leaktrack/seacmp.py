"""compare the two runs of sea.py: events per round, group by group"""
import pickle,numpy as np
A,B=[pickle.load(open(f'innov/sea_x1_{w}.pkl','rb')) for w in ('real','null')]
def per(z):
    n=z['names']; i=z['isx']; g=[z['grp'][k] for k,x in zip(n,i) if x]; p=z['p'][i].mean(1); return n,g,p
na,ga,pa=per(A); nb,gb,pb=per(B); ia={k:p for k,p in zip([k for k,x in zip(na,A['isx']) if x],pa)}; ib={k:p for k,p in zip([k for k,x in zip(nb,B['isx']) if x],pb)}
ks=list(ia); x=np.array([ia[k] for k in ks]); y=np.array([ib[k] for k in ks]); print('classes',len(ks),'sum of rates real %.4f null %.4f'%(x.sum(),y.sum()),'largest real',np.sort(x)[-12:].round(6),'largest null',np.sort(y)[-12:].round(6))
for q in (1e-5,2e-5,3e-5,5e-5,8e-5): print('classes above',q,'real',int((x>q).sum()),'null',int((y>q).sum()),'| sum real %.4f null %.4f'%(x[x>q].sum(),y[y>q].sum()))
gs=sorted(set(ga)); G=np.array([gs.index(A['grp'][k]) for k in ks]); print('group: classes, sum of rates real, null')
for i,g in enumerate(gs): print('  ',g,int((G==i).sum()),'%.5f %.5f'%(x[G==i].sum(),y[G==i].sum()))
o=np.argsort(-x)[:25]; print('largest in the real run'); 
for i in o: print('  ','%.1e null %.1e'%(x[i],y[i]),A['grp'][ks[i]],ks[i])
