"""lt9 against lt10 on the frozen Willow d=5 models, validation shots only (20000..): same decisions, how much faster. lt10same.py patch basis rounds shots"""
import sys; A=sys.argv[1:]; sys.argv=['x']; from wilpipe import *; import wilpipe,gev,fastmodel,lt10; fastmodel.on()
p,b,r,n=A[0],A[1],int(A[2]),int(A[3]); CF=json.load(open('FROZEN_wil.json')); fit=pickle.load(open(f'wfit/wil_{p}_{b}_leak_free.pkl','rb')); old=gev.as6; R={}
for nm,f in (('lt9',old),('lt10',lt10.as10)):
    gev.as6=f; decode('wil',p,b,'leak',fit,[r],20000,20002,CF['d5']); t=time.process_time(); o=decode('wil',p,b,'leak',fit,[r],20000,20000+n,CF['d5'])[r]; t=time.process_time()-t; R[nm]=o; print(p,b,r,nm,'failures',int(((o[0]>0)!=o[2]).sum()),'cpu %.0f us per round and shot'%(t/n/r*1e6),'levels',o[3],flush=True)
x,y=R['lt9'],R['lt10']; print('decisions changed',int(((x[0]>0)!=(y[0]>0)).sum()),'largest log odds difference %.2g'%np.abs(x[0]-y[0]).max(),'largest evidence difference %.2g'%np.abs(x[1]-y[1]).max())
