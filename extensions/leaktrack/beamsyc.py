"""Sycamore d5: does a bigger beam help? validation shots only"""
import sys; a_=sys.argv; sys.argv=['x']; from sycpipe import *; sys.argv=a_
f,n=sys.argv[1],int(sys.argv[2]); w=os.path.basename(f).split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; RS=[13,25]; pr,M=restore(S,p,b,pickle.load(open(f,'rb')),RS); L0={}
for name,LV in (('frozen',[(1e-3,1000,3.),(1e-4,1000,0.)]),('K 1000, 1e-4 for all',[(1e-4,1000,0.)]),('K 3000, 1e-4',[(1e-4,3000,0.)]),('K 3000, 1e-5',[(1e-5,3000,0.)]),('K 10000, 1e-5',[(1e-5,10000,0.)])):
    for r in RS:
        X,Y,_=s72.data(S,p,b,r,20000,20000+n); a=pr.args(M[r],r); t=time.process_time(); l,e,u=cascade(as6(M[r]),X,None,a,mode!='leak',levels=LV,flo=1e-3); t=time.process_time()-t; bad=(l>0)!=Y; L0.setdefault(r,l); tn=pred(S,p,b,r,'tensor_network_contraction',20000,20000+n)!=Y
        print(name,'r',r,'failures',int(bad.sum()),'claimed %.0f'%(1/(1+np.exp(np.abs(l)))).sum(),'tensor network',int(tn.sum()),'answers changed',int(((l>0)!=(L0[r]>0)).sum()),'us per round %.0f'%(1e6*t/n/r),flush=True)
