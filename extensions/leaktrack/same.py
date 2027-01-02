"""The fast engine (lt9.cpp) and the plain one (lt6.cpp) must give the same numbers. The fast one keeps the scores that steer the
search in single precision, so a state right at the cut can fall on the other side. The probabilities themselves stay in double precision.
same.py 72q|syc [shots]     learned model, validation shots, decoding and learning"""
import sys,os,ctypes,time; W=sys.argv[1] if len(sys.argv)>1 else '72q'; N=int(sys.argv[2]) if len(sys.argv)>2 else 200; sys.argv=['x']; os.environ['SIDE']='0'
if W=='syc': from sycpipe import *; FITS=[('sfit/syc_even_d5_at_q5_5_X_leak_free.pkl',[7,25]),('sfit/syc_even_d5_at_q5_5_Z_blind_free.pkl',[7,25])]
else: from gev import *; FITS=[('gfit/sample_11_d5_at_q5_5_X_leak_ev.pkl',[10,30]),('gfit/sample_11_d5_at_q5_5_X_blind_ev.pkl',[10,30])]
import lt2; lt2.lib('lt6')
class Old:
    lt9=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(lt2.__file__)),'liblt6.so')).lt6
for f,RS in FITS:
    w=os.path.basename(f).split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; bl=mode!='leak'; pr,M=restore(S,p,b,pickle.load(open(f,'rb')),RS)
    for r in RS:
        X,Y,_=data(S,p,b,r,20000,20000+N); a=pr.args(M[r],r); m=as6(M[r]); mo=as6(M[r]); mo.L5=Old()
        for dc in (1e-3,1e-4):
            k=dict(K=1000,dcut=dc,delta=dc/10,flo=1e-3,blind=bl,**a); t0=time.process_time(); l,e=m.run(X,**k); t1=time.process_time(); lo,eo=mo.run(X,**k); t2=time.process_time(); d=np.abs(l-lo)
            print(S,p,b,mode,'rounds',r,'cut',dc,'log-odds: largest difference %.1e, median %.0e, decisions changed %d of %d'%(d.max(),np.median(d),((l>0)!=(lo>0)).sum(),N),'| log-evidence %.1e'%np.abs(e-eo).max(),'| us per round %.0f -> %.0f'%(1e6*(t2-t1)/N/r,1e6*(t1-t0)/N/r),flush=True)
        n=N//4; k=dict(K=1000,dcut=1e-3,delta=1e-4,blind=bl,learn=True,labels=Y[:n],evw=1.,labw=.5,**a); A=m.run(X[:n],**k)[2]; B=mo.run(X[:n],**k)[2]; print('   learning, largest difference of any count %.1e'%max(np.abs(np.asarray(A[q])-np.asarray(B[q])).max() for q in A),flush=True)
