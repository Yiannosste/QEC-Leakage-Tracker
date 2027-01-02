"""validation on shots 20000..24999: a list of models against the final model, paired. evx2.py sample basis round,round base.pkl model.pkl .."""
from pairx import *; from lt11 import as11 as as10; from scipy.stats import binomtest
S,b,rs,f0,fs=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')],sys.argv[4],sys.argv[5:]; fit=fitof(S,b); os.makedirs('innov/val',exist_ok=True); T={}
def run(f,r,D,O):
    nm=os.path.basename(f)[:-4]; g=f'innov/val/{S}_{b}_{nm}_r{r}_5000.npz'
    if not os.path.exists(g):
        z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,[r],z,fit); m,a=as10(M[r]),pv.args(M[r],r); t=time.process_time(); q=[cas(m,D[i:i+1000],a) for i in range(0,len(D),1000)]; t=time.process_time()-t; l,e=np.concatenate([x[0] for x in q]),np.concatenate([x[1] for x in q]); np.savez(g,l=l,e=e,w=(l>0)!=O,t=t)
    w=np.load(g); return w['w'],w['e'],float(w['t']) if 't' in w.files else np.nan
for r in rs:
    D,O,_=data(S,P,b,r,20000,25000); O=O.ravel().astype(bool); a,e0,t0=run(f0,r,D,O)
    for f in fs:
        c,e,t=run(f,r,D,O); x,y=int((a&~c).sum()),int((c&~a).sum()); u=T.setdefault(f,[0,0,0,0]); u[0]+=int(a.sum()); u[1]+=int(c.sum()); u[2]+=x; u[3]+=y
        print(S,b,'r',r,os.path.basename(f)[:-4],'failures',int(a.sum()),'->',int(c.sum()),'(fixed %d broken %d)'%(x,y),'evidence %+.4f +- %.4f'%((e-e0).mean(),(e-e0).std()/len(e)**.5),'time x%.2f'%(t/t0),'| sum',u[0],'->',u[1],'p %.3f'%binomtest(u[2],max(u[2]+u[3],1)).pvalue,flush=True)
