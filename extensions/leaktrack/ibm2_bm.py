"""belief matching with the authors' own noise model of each circuit, on the same shots as the leak decoder. ibm2_bm.py part outdir threads group..."""
import sys,time; from multiprocessing import Pool; import ibm2; from ibm2 import *
def bm(a):
    c,D=a; from beliefmatching import BeliefMatching; return BeliefMatching(c.detector_error_model(decompose_errors=True,approximate_disjoint_errors=True),max_bp_iters=20).decode_batch(D)[:,0].astype(bool)
if __name__=='__main__':
    part_,out,thr=sys.argv[1],sys.argv[2],int(sys.argv[3]); ibm2.ALLOW_TEST=part_=='test'; os.makedirs(out,exist_ok=True)
    for g in sys.argv[4:]:
        f=f'{out}/{part_}_{g}_bm.npz'; t=time.time()
        if os.path.exists(f): continue
        A={}
        with Pool(thr) as p:
            for r in rounds(g):
                if r<1: continue
                P=[]; 
                for path in G[g][r]: # every state has its own circuit
                    c=circuit(path); d=_raw=ibm2._raw(path)[0]; d=d[part(len(d),part_)]; P.append(np.concatenate(p.map(bm,[(c,x) for x in np.array_split(d,max(1,len(d)//256))])))
                x=np.concatenate(P); O=data_of(g,r,part_)[1]; A[f'w{r}']=x!=O
        np.savez_compressed(f,**A); print('BM',g,part_,sum(int(v.sum()) for v in A.values()),{k:int(v.sum()) for k,v in A.items()},'of',sum(len(v) for v in A.values()),'%.0f s'%(time.time()-t),flush=True)
