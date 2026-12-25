"""validation of kalman.py on Willow: kalmanval.py basis model.pkl rounds tag lo hi [decode]   counts from shots lo..hi of every run, model from the 10 and 30 round runs"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from pairx import *; import stim,g72,kalman as drift; from lt11 import as11; from scipy.stats import binomtest
b,f,rs,tag,lo,hi,dec=A[0],A[1],[int(x) for x in A[2].split(',')],A[3],int(A[4]),int(A[5]),len(A)>6; S='wil'; z=pickle.load(open(f,'rb')); print(b,f,'taught by',z['rs']); fit=fitof(S,b)
def load(r,lo,hi):
    D=data(S,P,b,r,lo,hi)[0]; c=stim.Circuit.from_file(g72.path(S,P,b,r)+'/circuit_noisy_si1000.stim').get_detector_coordinates(); X=np.array([c[i][:3] for i in range(D.shape[1])]); t=X[:,2].astype(int); mid=[(tuple(x[:2]),u) for x,u in zip(X,t)]; ch=sorted({q for q,u in mid if 2<=u<=max(t)-2}); ix={q:i for i,q in enumerate(mid)}; R=max(t)-1
    E=np.zeros((len(D),R+1,len(ch)),np.uint8)
    for u in range(1,R):
        for k,q in enumerate(ch): E[:,u,k]=D[:,ix[q,u]] if (q,u) in ix else 0
    return ch,E
if __name__=='__main__':
    st={}; t0=time.time()
    for r in sorted(set(rs)|{int(x) for x in z['rs']}):
        ch,E=load(r,0,20000); F=drift.sets(ch); st[r]=drift.stat(drift.moments(E,F)); m=E.shape[1]-7
        st[r,'n']=20000*m; print('run',r,'middle layers',m,'sets',len(F),'%.0f s'%(time.time()-t0),flush=True)
    ref=[st[int(r)] for r in z['rs']]; w=np.array([float(st[int(r),'n']) for r in z['rs']]); w/=w.sum(); print('weights of the learning runs',w.round(3))
    for r in rs:
        if (lo,hi)==(0,20000): new=st[r]
        else: ch,E=load(r,lo,hi); new=drift.stat(drift.moments(E,F))
        print('run',r); q,g,K=drift.update(z,ch,F,new,ref,w); k=np.argsort(-np.abs(g-1)*np.sqrt(z['p'][K,0]))[:8]; print('   largest changes:',', '.join('%s %.4f x%.2f'%(sorted({(float(x),float(y)) for x,y,_ in z['ci'][K[i]][2]}),z['p'][K[i],0],g[i]) for i in k)); o='clk/kal_%s_%s_r%d.pkl'%(tag,b,r); pickle.dump(q,open(o,'wb'))
        if dec:
            D,O,_=data(S,P,b,r,20000,25000); O=O.ravel().astype(bool); pv,M,_x=loadany(S,b,[r],q,fit); m,a=as11(M[r]),pv.args(M[r],r); u=[cas(m,D[i:i+500],a,levels=[(1e-4,1000,0.)],flo=1e-3) for i in range(0,len(D),500)]; l,e=np.concatenate([x[0] for x in u]),np.concatenate([x[1] for x in u]); np.savez('innov/val/wil_%s_kal_%s_r%d_5000_fine.npz'%(b,tag,r),l=l,e=e,w=(l>0)!=O)
            h=np.load('innov/val/wil_%s_%s_r%d_5000_fine.npz'%(b,os.path.basename(f)[:-4],r)); v=(l>0)!=O; x,y=int((h['w']&~v).sum()),int((v&~h['w']).sum()); print('   VAL',b,r,'failures',int(h['w'].sum()),'->',int(v.sum()),'(fixed %d broken %d, p %.3f) evidence %+.4f +- %.4f per shot'%(x,y,binomtest(x,max(x+y,1)).pvalue,(e-h['e']).mean(),(e-h['e']).std()/len(e)**.5),'%.0f s'%(time.time()-t0),flush=True)
