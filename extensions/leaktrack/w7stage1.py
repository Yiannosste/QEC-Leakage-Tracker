"""Willow d=7, first stage of learning: single faults, leaks and kicks, no pairs yet. No labels, shots 0..19999 of the 10 and 30 round runs, settings of FROZEN_wil.json. w7stage1.py basis"""
import sys; b=sys.argv[1]; sys.argv=['x']; from wilpipe import *; import fastmodel; fastmodel.on()
S,p='wil','d7_at_q6_7'; C=json.load(open('FROZEN_wil.json'))['d7']; c=C['leak']; t=time.time(); f=f'wfit/{S}_{p}_{b}_leak_stage1.pkl'
if not os.path.exists(f):
    pr,M=fit5(S,p,b,'leak',c['em_iters'],c['em_shots'],dcut=C['em_dcut'],delta=C['em_dcut']/10,K=C['K'],tag='d7 stage 1'); pickle.dump(dict(gpipe.pick(pr,{}),side=False),open(f,'wb')); print('learned in %.0f s, cpu %.0f s'%(time.time()-t,time.process_time()),'faults per round %.3f'%(pr.p[pr.ix[30]].mean(1).sum()/30),'leaked at any time %.4f'%float((pr.b/(pr.b+pr.d)).sum()),flush=True)
fit=pickle.load(open(f,'rb')); t=time.time(); c0=time.process_time(); o=decode(S,p,b,'leak',fit,[10],20000,22000,C)[10]; print('validation r 10, 2000 shots: failures',int(((o[0]>0)!=o[2]).sum()),{k:int((pred(S,p,b,10,d,20000,22000)!=o[2]).sum()) for k,d in ev72.DECS.items()},'%.0f us per round'%((time.process_time()-c0)/2000/10*1e6),'levels',o[3],flush=True)
