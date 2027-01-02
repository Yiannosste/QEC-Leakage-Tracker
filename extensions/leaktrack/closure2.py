"""closure: if the learned noise were the whole truth, real shots and shots drawn from the learned model would fail equally often.
closure2.py sample basis model.pkl rounds real_shots model_shots out.json"""
import sys,json; from pairx import *; from lt10 import as10; from fsamp2 import fsample2
S,b,f,rs,nr,nm,out=sys.argv[1],sys.argv[2],sys.argv[3],[int(x) for x in sys.argv[4].split(',')],int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]; fit=fitof(S,b); z=pickle.load(open(f,'rb')); pv,M,_x=loadany(S,b,rs,z,fit); R={}
def dec(m,a,D): q=[cas(m,D[i:i+1000],a) for i in range(0,len(D),1000)]; return np.concatenate([x[0] for x in q]),np.concatenate([x[1] for x in q])
for r in rs:
    m,a=as10(M[r]),pv.args(M[r],r); D,O,_=data(S,P,b,r,0,nr); O=O.ravel().astype(bool); l,e=dec(m,a,D); D2,O2=fsample2(M[r],a,nm,np.random.default_rng(77+r)); O2=np.asarray(O2).ravel().astype(bool); l2,e2=dec(m,a,D2); w,w2=(l>0)!=O,(l2>0)!=O2; ex=lambda l:float((1/(1+np.exp(np.abs(l)))).mean())
    R[r]=dict(real=[int(w.sum()),nr],model=[int(w2.sum()),nm],exp_real=ex(l),exp_model=ex(l2),ev_real=float(e.mean()),ev_model=float(e2.mean()),det_real=float(D.mean()),det_model=float(D2.mean()))
    print(S,b,os.path.basename(f),'r',r,'fail: real %.3f %% model %.3f %% ratio %.3f +- %.3f'%(w.mean()*100,w2.mean()*100,w.mean()/w2.mean(),w.mean()/w2.mean()*np.sqrt(1/w.sum()+1/w2.sum())),'| own estimate real %.3f %% model %.3f %%'%(ex(l)*100,ex(l2)*100),'| evidence real %.3f model %.3f'%(e.mean(),e2.mean()),'| detections real %.4f model %.4f'%(D.mean(),D2.mean()),flush=True)
json.dump(R,open(out,'w'))
