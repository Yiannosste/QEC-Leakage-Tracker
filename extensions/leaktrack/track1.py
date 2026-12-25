"""one simulated shot, d=5, 40 rounds: which qubits does the decoder think are leaked?"""
from emrec import *; import pickle
c=memory_circuit(5,40,3e-3); S=LeakySampler(c); n=640; D,O,rec=S.sample(n,1e-3,12.,seed=4242,pL_measure=0.)
lk=np.zeros(S.nq,bool); lk[S.data_q]=True; m=LT3.from_circuit(c,pL=1e-3,tau=12.,leakable=lk).prep(); b=np.where(m.pB>0,1e-3,0)
ns=rec.any(2).sum(1); dur=rec.sum((1,2)); co=c.get_final_qubit_coordinates(); bulk=[q for q in S.data_q if 3<=co[q][0]<=7 and 3<=co[q][1]<=7]
ix=[i for i in range(n) if ns[i]==1 and 9<=dur[i]<=16 and rec[i].any(1).argmax() in bulk and rec[i,:,:6].sum()==0 and rec[i,:,-6:].sum()==0]; print(len(ix),'shots fit')
ix=np.array(ix[:24]); l,e,A,oc=m.run(D[ix].astype(np.uint8),learn=True,occ=True,K=1000,dcut=1e-4,delta=1e-5,pB=b,pD=np.full((S.nq,m.R),1/12.)); l0,e0=m.run(D[ix].astype(np.uint8),K=1000,dcut=1e-4,delta=1e-5,blind=True)
X=np.array([c.get_detector_coordinates()[i] for i in range(c.num_detectors)]); out=[]
for k,i in enumerate(ix):
    q=int(rec[i].any(1).argmax()); t=rec[i,q]; p=oc[k,q]; oth=oc[k].copy(); oth[q]=0; print(i,'qubit',q,co[q],'leaked',t.argmax(),'to',len(t)-1-t[::-1].argmax(),'posterior inside %.2f outside %.3f'%(p[t].mean(),p[~t].mean()),'worst other %.2f'%oth.max(),'llr %.1f blind %.1f'%(l[k],l0[k]),'label',int(O[i].any()))
    out.append(dict(i=int(i),q=q,truth=t,post=p,other=oth,det=D[i],llr=l[k],llr0=l0[k],label=bool(O[i].any())))
pickle.dump(dict(shots=out,X=X,co=co),open('track1.pkl','wb'))
