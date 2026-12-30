"""writes FROZEN_stability.json. mk_freeze_stab.py version=pattern ...   ({g} = group)"""
import json,hashlib,sys,os
R=[]; LV=[[1e-3,1000,3.],[1e-4,1000,0.]]
for x in sys.argv[1:]:
    v,p=x.split('=')
    for g in ('base','0.15','0.3','0.45','0.6','0.8','1.0'):
        f=p.replace('{g}','base' if g=='base' else 'a'+g); R.append(dict(group=g,version=v,leak=v!='blind',levels=LV,file=f,sha256=hashlib.sha256(open(f,'rb').read()).hexdigest()))
json.dump(dict(what='ibm_berlin stability runs of Lange et al. (Zenodo 23335425), d=3, 17 runs: T=5..100, and T=20, 100 at six rotation angles',split='their 80/10/10 split, seed 42. Learning on train shots, every choice on validation shots, test shots scored once with this file',
 versions=dict(lab='leak decoder, learned with the labels of the train shots',v1='leak decoder, rates learned without labels',blind='learned with labels, leak tracking off'),main='lab against GNN-RNN (Lange et al.), all 17 test sets together, exact McNemar test',
 disclosure='The leak decoder has never decoded these test shots. Other decoders of this project were scored on them before (VoteNet, StreamNet, UniNet, matching and others), and I know their test results and the published ones of GNN-RNN.',
 kinds='a',bins=[5,10,20,40,70],engine='lt11.cpp',models=R),open('FROZEN_stability.json','w'),indent=1); print(len(R),'models')
