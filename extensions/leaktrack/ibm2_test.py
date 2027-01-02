"""The one-time test of ibm_boston and ibm_miami. Opens the test half only with a freeze file that names every model by its checksum, and never scores a model twice.
ibm2_test.py freeze modeldir choices.json FROZEN_ibm2.json     choices: {family: {version: settings}}
ibm2_test.py run FROZEN_ibm2.json modeldir outdir group [versions]"""
import sys,re,time,hashlib; import ibm2; from ibm2 import *
def family(g): return ('stab_ignored' if 'ignored' in g else 'stab') if isstab(g) else g[:3]+'_d'+(re.findall(r'_d(\d)_',g) or ['5'])[0]   # the mia2 runs are d = 5
def sha(f): return hashlib.sha256(open(f,'rb').read()).hexdigest()
if __name__=='__main__' and sys.argv[1]=='freeze':
    d,ch,out=sys.argv[2:5]; ch=json.load(open(ch)); assert not os.path.exists(out),'already frozen'
    json.dump(dict(what=__doc__.split('\n')[0],levels=LV,choices=ch,models={g:{v:sha(f'{d}/{g}_{v}.pkl') for v in ch[family(g)]} for g in G if family(g) in ch and not g.startswith('bos0601_d5')}),open(out,'w'),indent=1)
elif __name__=='__main__':
    Z=json.load(open(sys.argv[2])); d,out,g=sys.argv[3:6]; vs=sys.argv[6].split('+') if len(sys.argv)>6 else list(Z['models'][g]); os.makedirs(out,exist_ok=True); ibm2.ALLOW_TEST=True
    for v in vs:
        f=f'{out}/test_{g}_{v}.npz'; t=time.time()
        if os.path.exists(f): print('already scored',g,v); continue
        assert sha(f'{d}/{g}_{v}.pkl')==Z['models'][g][v],'not the frozen model'
        z=pickle.load(open(f'{d}/{g}_{v}.pkl','rb')); M={r:as11(model2(g,r,z['extra'],tuple(z.get('bins',())))) for r in rounds(g) if r>=1}; pr=Par(M).load(z); a={}
        k,ev,nll,n=fails2(g,M,pr,'test',z['leak'],levels=[tuple(x) for x in Z['levels']],thr=1,out=a); np.savez_compressed(f+'.tmp.npz',**a); os.replace(f+'.tmp.npz',f); print('TEST',g,v,sum(k.values()),'of',n,k,'%.0f s'%(time.time()-t),flush=True)
