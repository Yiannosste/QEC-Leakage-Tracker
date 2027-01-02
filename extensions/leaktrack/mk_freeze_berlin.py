import json,hashlib,sys,pickle
P={'d3_q36':'memory_d3_q36','d3_q85':'memory_d3_q85','d5_q85':'memory_d5_q85'}; F=json.load(open('berlin/choice.json')); R=[]
for v in ('lab','v3','v1','blind'):
    for k,p in P.items():
        f=F[v][k]; o=pickle.load(open(f,'rb')).get('opt') or {}; lv=[[1e-3,1000,3.],[1e-4,1000,0.]]
        R.append(dict(patch=p,version=v,leak=v!='blind',levels=lv,file=f,sha256=hashlib.sha256(open(f,'rb').read()).hexdigest()))
J=dict(what='ibm_berlin memory runs of Lange et al. (Zenodo 23335425): d=3 (two patches) and d=5, 5 to 50 rounds, 10,000 test shots per run',
 split='their 80/10/10 split, seed 42. Learning on train shots, every choice on validation shots, test shots scored once with this file',
 versions=dict(lab='final version with the last learning stage on labels (train shots)',v3='final version without labels: leaks and found error pairs',v1='first version without labels: leaks, no found error pairs',blind='same start, same label stage, leak tracking off'),
 main='lab against GNN-RNN (Lange et al., trained on the labels of the same train shots), failures on the same 150,000 test shots',
 disclosure='The leak decoder has never decoded these test shots. Other decoders of this project were scored on them before (UML, UniNet, matching, belief matching, exact sum), and I know their test results and the published ones of GNN-RNN.',
 rounds=[5,10,20,30,50],out='berlin/test',part='test',engine='lt11.cpp',models=R)
json.dump(J,open('FROZEN_berlin.json','w'),indent=1); print(len(R),'models')
