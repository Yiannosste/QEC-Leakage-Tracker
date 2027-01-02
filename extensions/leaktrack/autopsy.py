"""confident mistakes: what does the decoder believe, and what would it have to believe to get the right answer? autopsy.py fit.pkl r minLLR maxshots"""
import sys; from gev import *
f,r,thr,k=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=as6(M[r]); a=pr.args(M[r],r); nv=3000
D,O,Q=data(S,p,b,r,20000,20000+nv); L=np.load(f'gval/{nm}.npz')[f'llr{r}']; bad=np.nonzero(((L>0)!=O)&(np.abs(L)>thr))[0][:k]; print(nm,'r',r,'confident mistakes',len(bad)); X=m.xyz
c=stim.Circuit.from_file(path(S,p,b,10)+'/circuit_noisy_si1000.stim').get_final_qubit_coordinates(); P=[tuple(int(v) for v in c[int(i)]) for i in m.ids]
kw=dict(K=5000,dcut=1e-6,delta=1e-7,flo=1e-3,learn=True,occ=True,blind=mode!='leak')
def show(e,oc):
    j=np.nonzero(e>.25)[0]; o=[]
    for i in j: d,ob,_=m.mech[i]; o.append((min(X[x][2] for x in d),'%.2f p=%.0e %s%s'%(e[i],a['mp'][i],' '.join('(%g,%g,%g)'%(round(X[x][0],1),round(X[x][1],1),X[x][2]) for x in d),' L' if ob else '')))
    return [x[1] for x in sorted(o)],[(P[q],[int(t) for t in np.nonzero(oc[q]>.3)[0]]) for q in np.nonzero(oc.max(1)>.3)[0]]
for s in bad:
    d=D[s:s+1]; out=[]
    for lab in (O[s],not O[s]): z=m.run(d,labels=np.array([lab]),labw=1.,evw=0.,**kw,**a); out.append((z[1][0],show(z[2]['err'].sum(1),z[3][0])))
    ev=d[0][m.key]; A,B=out[0][1],out[1][1]; print('\nshot',s,'LLR %.1f'%L[s],'label',int(O[s]),'detections',int(ev.sum()),'leaks true side',A[1],'| wrong side',B[1])
    ca,cb=set(x[5:] for x in A[0]),set(x[5:] for x in B[0]); print('  only in the true explanation:'); [print('     ',x) for x in A[0] if x[5:] not in cb]; print('  only in the decoder\'s explanation:'); [print('     ',x) for x in B[0] if x[5:] not in ca]
