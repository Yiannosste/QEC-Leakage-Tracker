"""is the learned model a fixed point of EM? one E step on real shots and one on shots drawn from the model; for an exact E step the second must return the model's own rates. emfix.py fit.pkl r shots dcut"""
import sys; from gev import *; from fsamp import fsample
f,r,n,dc=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); nm=os.path.basename(f)[:-4]; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; fit=pickle.load(open(f,'rb')); pr,M=restore(S,p,b,fit,[r]); m=M[r]; a=pr.args(m,r); rng=np.random.default_rng(12)
Ds,Os=fsample(m,a,n,rng,True); D,O,Q=data(S,p,b,r,0,n); c=stim.Circuit.from_file(path(S,p,b,10)+'/circuit_noisy_si1000.stim').get_final_qubit_coordinates(); P=[tuple(int(v) for v in c[int(i)]) for i in m.ids]; res={}
for name,Y in (('real',D),('model',Ds)):
    t=time.time(); z=as6(m).run(Y,K=1000,dcut=dc,delta=dc/10,flo=1e-3,learn=True,**a); A=z[2]; res[name]=A; print(name,'ev %.3f'%z[1].mean(),'%.0f s'%(time.time()-t),flush=True)
pB,pD=np.asarray(a['pB']),np.asarray(a['pD']); mb=pB[:,3:-3].mean(1); md=pD[:,3:-3].mean(1); tot={k:(res[k]['birth'].sum(1)/n,res[k]['back'].sum(1)/np.maximum(res[k]['back'].sum(1)+res[k]['stay'].sum(1),1e-9)) for k in res}
o=np.argsort(-tot['real'][0]*1/np.maximum(tot['real'][1],1e-3))[:14]; print('qubit | birth per round, return per round of the model | births per shot expected, seen in real, in model shots | return seen in real, in model shots')
for q in o: print(P[q],'%.5f %.3f | %.4f %.4f %.4f | %.3f %.3f'%(mb[q],md[q],pB[q].sum(),tot['real'][0][q],tot['model'][0][q],tot['real'][1][q],tot['model'][1][q]))
print('all qubits: births expected %.3f real %.3f model %.3f'%(pB.sum(),tot['real'][0].sum(),tot['model'][0].sum()))
e={k:res[k]['err'].sum(1)/n if res[k]['err'].ndim==2 else res[k]['err']/n for k in res}; print('Pauli errors per shot: model %.3f, real %.3f, model shots %.3f'%(np.asarray(a['mp']).sum(),e['real'].sum(),e['model'].sum()))
