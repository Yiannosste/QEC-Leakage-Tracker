"""Adds up the runs of whatgains.py and whatgainsw.py: failures on validation shots for every pair (decoder | noise model). Exact two-sided sign test between chosen pairs.
gainsjson.py out.json"""
import json,glob,collections,sys,re,numpy as np
from scipy.stats import binomtest
S={'72q_with_leakage_removal':'gains/sample_07_?','72q_without_leakage_removal':'gains/sample_11_?','willow_d7':'gains/w7_?','willow_d5':'gains/w5_*_?'}; out={}
C=[('my sum | Google, tuned on labels','Harmony | Google, tuned on labels'),('my sum | mine, final','my sum | Google, tuned on labels'),('my sum | mine, final','my sum | mine, final without leaks'),('my sum | Google, tuned on labels (Libra)','Libra | Google, tuned on labels'),('my sum | mine, final','my sum | Google, tuned on labels (Libra)')]
for n,p in S.items():
    fs=sorted(glob.glob(p+'_r*.npz')); T=collections.Counter(); W={c:[0,0] for c in C}; N=0
    for f in fs:
        z=np.load(f); O=z['O']; N+=len(O)
        for k in z.files:
            if k!='O': T[k]+=int((z[k]!=O).sum())
        for a,b in C:
            if a in z.files and b in z.files: x,y=z[a]!=O,z[b]!=O; W[a,b][0]+=int((x&~y).sum()); W[a,b][1]+=int((y&~x).sum())
    if not N: continue
    out[n]=dict(shots=N,runs=len(fs),failures=dict(sorted(T.items(),key=lambda t:-t[1])),pairs=[dict(a=a,b=b,only_a_fails=u,only_b_fails=v,p=binomtest(u,u+v).pvalue) for (a,b),(u,v) in W.items() if u+v])
json.dump(dict(what='validation shots 20000 to 24999 of each run, labels only used to count failures',sets=out),open(sys.argv[1],'w'),indent=1)
for n,o in out.items():
    print(n,o['shots'],'shots'); [print('  %6d  %s'%(v,k)) for k,v in o['failures'].items()]; [print('   ',q['a'],'against',q['b'],q['only_a_fails'],q['only_b_fails'],'p %.1e'%q['p']) for q in o['pairs']]
