"""validation of a fit file with the frozen decode settings, chosen rounds. cval.py fit.pkl name [rounds] [shots] [threads]"""
import sys; from gev import *
f,nm=sys.argv[1:3]; rs=eval(sys.argv[3]) if len(sys.argv)>3 else RSG; nv=int(sys.argv[4]) if len(sys.argv)>4 else 3000; w=nm.split('_'); S='_'.join(w[:2]); p='_'.join(w[2:6]); b,mode=w[6:8]; C=json.load(open('FROZEN_google.json'))[p[:2]]; fit=pickle.load(open(f,'rb')); th=int(sys.argv[5]) if len(sys.argv)>5 else 1; pr,M=restore(S,p,b,fit,rs); t=time.time(); o={}
for r in rs:
    X,O,Q=data(S,p,b,r,20000,20000+nv); l,e,u=cascade(as6(M[r]),X,None,pr.args(M[r],r),mode!='leak',levels=[tuple(x) for x in C['levels']],flo=C['floor'],threads=th); o[r]=(l,e,O,u)
report(os.path.basename(f)+' '+nm,o,nv,t,S,p,b); print('per round count',{r:int(((v[0]>0)!=v[2]).sum()) for r,v in o.items()},flush=True)
z=f'gval/{nm}_ev.npz'
if os.path.exists(z): z=np.load(z); print('old fit, same shots',{r:int(((z[f'llr{r}'][:nv]>0)!=o[r][2]).sum()) for r in rs},'total',sum(int(((z[f'llr{r}'][:nv]>0)!=o[r][2]).sum()) for r in rs)); a=np.concatenate([(o[r][0]>0)!=o[r][2] for r in rs]); c=np.concatenate([(z[f'llr{r}'][:nv]>0)!=o[r][2] for r in rs]); print('only new fails',int((a&~c).sum()),'only old fails',int((c&~a).sum()))
