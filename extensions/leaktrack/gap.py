"""How much harder are real shots than shots drawn from the learned model? Same decoder settings on both.
gap.py fit.pkl r shots"""
import sys; from gev import *; from fsamp import fsample
f,r,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); nm=os.path.basename(f)[:-4]; w=nm.split('_')
S,p,b,mode=('sample_11','d5_at_q5_5','X','leak') if nm.startswith('cem') else ('_'.join(w[:2]),'_'.join(w[2:6]),w[6],w[7]); fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(17)
D,O=fsample(m,a,n,rng,mode=='leak'); X,Y,_=data(S,p,b,r,20000,20000+min(n,5000)); LV=[(1e-3,1000,3.),(1e-4,1000,0.)]
print(nm,'leak births per shot %.3f'%(pr.b0.sum()*(M[r].pB[:,0]>0).mean()+pr.b.sum()*(r-1)),flush=True)
for name,d,o in (('model',D,O),('real',X,Y)):
    t=d.sum(1); l,e,u=cascade(as6(m),d,None,a,mode!='leak',levels=LV,flo=1e-3); print('  %-6s'%name,'shots',len(d),'failures %.4f +- %.4f'%(((l>0)!=o).mean(),np.sqrt(((l>0)!=o).mean()/len(d))),'claimed %.4f'%(1/(1+np.exp(np.abs(l)))).mean(),'evidence %.2f sd %.2f'%(e.mean(),e.std()),'detections %.2f var/mean %.2f'%(t.mean(),t.var()/t.mean()),flush=True)
