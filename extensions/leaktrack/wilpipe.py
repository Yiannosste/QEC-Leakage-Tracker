"""Google Willow 105Q (Zenodo 13273331) through the same pipeline as Google 72Q (gpipe.py, gev.py), detection events only, no labels.
Fit: shots 0..19999 of the 10 and 30 round runs. Validation: 20000..24999. Test: 25000.. (scored once). Rates are tied in time, so the fit carries over to longer runs.
wilpipe.py free|test part parts patch,patch..     wilpipe.py val file.pkl [rounds] [shots]"""
import os; os.environ['SIDE']='0'
import sys,json,time,pickle,numpy as np,stim,g72,copy
WR=os.environ.get('WILLOW_ROOT','google_105Q_surface_code_d3_d5_d7'); RFIT=[10,30]; RALL=[10,30,50,70,90,110,130,150,170,190,210,230,250]
g72.path=lambda S,patch,b,r:f'{WR}/{patch}/{b}/r{r:02d}'; g72.RSG=list(RFIT); _m=g72.model
def pred(S,patch,b,r,dec,lo=0,hi=25000): return g72.rd(f'{g72.path(S,patch,b,r)}/decoding_results/{dec}/obs_flips_predicted.b8',50000,1)[lo:hi,0].astype(bool)
g72.pred=pred; import ev72; ev72.DECS={'cm':'correlated_matching_decoder_with_rl_optimized_prior','ha':'harmony_decoder_with_rl_optimized_prior','li':'libra_decoder_with_rl_optimized_prior'}
import s72; from lt5 import LT5
_i=s72.P5.__init__; s72.P5.__init__=lambda s,models,side=None:_i(s,models,False); _M={}
def model5(S,patch,b,r):
    if (patch,b,r) not in _M: m=copy.copy(g72.model(S,patch,b,r)); m.__class__=LT5; m.prep5(); m.nmeas=0; _M[patch,b,r]=m
    return _M[patch,b,r]
s72.SIDE=False; s72.model5=model5; s72.data=lambda S,patch,b,r,lo=0,hi=25000:(*g72.shots(S,patch,b,r,lo,hi),np.zeros((hi-lo,1),np.uint8))
import gev; from gev import *
assert gpipe.RSG==RFIT and gpipe.data is s72.data and gpipe.pairs.model5 is model5
def eps(E,n,rounds):
    r=np.array(rounds,float); E=np.clip(np.array(E,float),.5/n,.4999); F=1-2*E; w=F/np.sqrt(4*E*(1-E)/n); return .5*(1-np.exp(np.polyfit(r,np.log(F),1,w=w)[0])) if len(r)>1 else .5*(1-F[0]**(1/r[0]))
if __name__=='__main__':
    CF=json.load(open('FROZEN_wil.json')); [os.makedirs(x,exist_ok=True) for x in ('wfit','wtest','wval')]
    if sys.argv[1]=='val':
        f=sys.argv[2]; rs=eval(sys.argv[3]) if len(sys.argv)>3 else [10,30,50]; nv=int(sys.argv[4]) if len(sys.argv)>4 else 5000; n=os.path.basename(f)[:-4]; w=n.split('_'); S='wil'; p='_'.join(w[1:5]); b,mode,kind=w[5:8]; C=CF[p[:2]]; t=time.time(); fit=pickle.load(open(f,'rb')) 
        for r in rs:
            t=time.time(); o=decode(S,p,b,mode,fit,[r],20000,20000+nv,C)[r]; G={k:int((pred(S,p,b,r,d,20000,20000+nv)!=o[2]).sum()) for k,d in ev72.DECS.items()}; np.savez_compressed(f'wval/{n}_r{r}.npz',llr=o[0].astype(np.float32),ev=o[1].astype(np.float32)); print(n,'r',r,'fails',int(((o[0]>0)!=o[2]).sum()),'exp %.0f'%(1/(1+np.exp(np.abs(o[0])))).sum(),'ev %.3f'%o[1].mean(),o[3],'%.0f us/round'%((time.time()-t)/nv/r*1e6),G,flush=True)
        sys.exit()
    what,part,parts=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); ps=sys.argv[4].split(','); modes=sys.argv[5].split(',') if len(sys.argv)>5 else ['leak','blind']
    RT=eval(sys.argv[6]) if len(sys.argv)>6 else CF['test_rounds']; assert set(RT)<=set(CF['test_rounds'])   # optional: only some of the frozen test rounds now
    jobs=[('wil',p,b,m) for p in ps for b in 'XZ' for m in modes]
    for S,p,b,m in jobs[part::parts]:
        n=f'{S}_{p}_{b}_{m}'; C=CF[p[:2]]; f=f'wfit/{n}_free.pkl'
        if what=='free':
            if not os.path.exists(f): pickle.dump(dict(gpipe.fitfree(S,p,b,m,C),side=False),open(f,'wb'))
        elif os.path.exists(f):
            fit=pickle.load(open(f,'rb'))
            for r in RT:
                g=f'wtest/{n}_r{r}.npz'
                if os.path.exists(g): continue
                t=time.time(); lo=CF['test_from']; o=decode(S,p,b,m,fit,[r],lo,lo+CF['test_shots'],C)[r]; np.savez_compressed(g,llr=o[0].astype(np.float32),ev=o[1].astype(np.float32)); print('scored',g,round(time.time()-t),'s',flush=True)
